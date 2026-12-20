"""A stand-in for llama-server, stdlib only, run as `python -I tests/fake_llama_server.py <llama-server flags>`.

argv and env are fixed by the code under test, so behaviour comes from the file passed with -m (a small JSON
in the tests' "gguf"). What the child actually received is written next to it, so tests prove the process
boundary and not just what Python built: <model>.record.json and <model>.requests.jsonl.

Behaviour keys (defaults): mode ok | never_healthy | exit_early | slow_chat | http_500 | bad_json | drop (closes the chat connection without a reply); load_s 0.2;
reply "ECHO: <last user content>"; chat_delay_s 0; exit_code 1; stderr_line; grandchild false.
It exits by itself after 120 s so a broken test can never leave a permanent orphan.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WATCHDOG_S = 120


def _parser() -> argparse.ArgumentParser:
    # Strict on purpose: a flag added to llm.py must be added here too, which is the prompt to re-check it
    # against the real `llama-server --help` (P3A-04).
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("-m", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--api-key", required=True)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--no-webui", action="store_true")
    p.add_argument("--no-slots", action="store_true")
    p.add_argument("-c", type=int, required=True)
    p.add_argument("-np", type=int, required=True)
    p.add_argument("-ngl", required=True)
    p.add_argument("-s", type=int, required=True)
    p.add_argument("--reasoning", required=True)
    p.add_argument("-dev")
    return p


def _write_atomic(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def main() -> int:
    args = _parser().parse_args()
    if args.host != "127.0.0.1" or not args.offline:
        print("fake llama-server: refusing a non-loopback host or a missing --offline", file=sys.stderr, flush=True)
        return 3
    with open(args.m, encoding="utf-8") as f:
        beh = json.load(f)
    mode = beh.get("mode", "ok")
    load_s = float(beh.get("load_s", 0.2))
    reply_cfg = beh.get("reply")
    chat_delay = float(beh.get("chat_delay_s", 0))

    grandchild_pid = None
    if beh.get("grandchild"):
        gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        grandchild_pid = gc.pid

    record = {"pid": os.getpid(), "argv": sys.argv[1:], "env": dict(os.environ), "cwd": os.getcwd(),
              "bound": None, "grandchild_pid": grandchild_pid}
    record_path = args.m + ".record.json"
    requests_path = args.m + ".requests.jsonl"

    if mode == "exit_early":
        _write_atomic(record_path, json.dumps(record))
        print(beh.get("stderr_line", "error loading model: fake"), file=sys.stderr, flush=True)
        return int(beh.get("exit_code", 1))

    threading.Timer(WATCHDOG_S, lambda: os._exit(0)).start()
    started = time.monotonic()
    state = {"active": 0}
    lock = threading.Lock()
    file_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *a):
            pass

        def _send(self, status: int, body: str) -> None:
            self._resp = (status, body)  # sent by _flush() after the request is recorded

        def _flush(self, ctype: str = "application/json") -> None:
            if self._resp is None:  # mode drop: close without a reply
                self.close_connection = True
                self.connection.shutdown(2)
                return
            status, body = self._resp
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _auth_ok(self) -> bool:
            return self.headers.get("Authorization") == "Bearer " + args.api_key

        def _log(self, entry: dict) -> None:
            with file_lock, open(requests_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

        def do_GET(self):
            t0 = time.time()
            if self.path == "/health":
                loading = mode == "never_healthy" or time.monotonic() - started < load_s
                if loading:
                    self._send(503, json.dumps({"error": {"code": 503, "message": "Loading model",
                                                          "type": "unavailable_error"}}))
                else:
                    self._send(200, json.dumps({"status": "ok"}))
            else:
                self._send(404, json.dumps({"error": {"message": "not found"}}))
            self._log({"method": "GET", "path": self.path, "auth_ok": self._auth_ok(), "body": None,
                       "active": 1, "t_start": t0, "t_end": time.time()})
            self._flush()

        def do_POST(self):
            t0 = time.time()
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length).decode("utf-8", "replace")
            try:
                body = json.loads(raw)
            except ValueError:
                body = None
            with lock:
                state["active"] += 1
                active = state["active"]
            try:
                if self.path != "/v1/chat/completions":
                    self._send(404, json.dumps({"error": {"message": "not found"}}))
                elif not self._auth_ok():
                    self._send(401, json.dumps({"error": {"message": "Invalid API Key",
                                                          "type": "authentication_error"}}))
                else:
                    if chat_delay:  # mode slow_chat, or any mode that sets chat_delay_s
                        time.sleep(chat_delay)
                    if mode == "drop":
                        self._resp = None
                    elif mode == "http_500":
                        self._send(500, json.dumps({"error": {"message": "fake failure"}}))
                    elif mode == "bad_json":
                        self._send(200, "not json")
                    else:
                        msgs = (body or {}).get("messages") or []
                        users = [m.get("content", "") for m in msgs if m.get("role") == "user"]
                        reply = reply_cfg if reply_cfg is not None else "ECHO: " + (users[-1] if users else "")
                        p_tok = sum(len(str(m.get("content", "")).split()) for m in msgs)
                        c_tok = len(reply.split())
                        self._send(200, json.dumps({
                            "id": "chatcmpl-fake", "object": "chat.completion", "model": os.path.basename(args.m),
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply},
                                         "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok,
                                      "total_tokens": p_tok + c_tok}}))
            finally:
                with lock:
                    state["active"] -= 1
                self._log({"method": "POST", "path": self.path, "auth_ok": self._auth_ok(), "body": body,
                           "active": active, "t_start": t0, "t_end": time.time()})
            self._flush()

    ThreadingHTTPServer.daemon_threads = True
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    record["bound"] = [server.server_address[0], server.server_address[1]]
    _write_atomic(record_path, json.dumps(record))
    print(f"fake llama-server listening on {record['bound'][0]}:{record['bound'][1]}", file=sys.stderr, flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
