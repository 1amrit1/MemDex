"""Exact (brute-force) nearest neighbours over the vectors stored in the collection.

It measures HNSW against the truth in `memdex eval` and never serves `search`, `rules` or the hook (G-003 item 1
chose a wider HNSW search, not exact serving).

Vectors and the filter both come from Chroma's own API, so an incrementally updated index and every
`build_where` operator are read exactly as `search` reads them (P1-04: a raw reader gave a false 25/33 after an
incremental ingest, and a hand-written `$ne` mask a false 13/33).
"""

from __future__ import annotations

import json
import time

import numpy as np

from memdex.search import Hit, hit_from_record


class ExactIndex:
    def __init__(self, coll, ids: list[str], docs: list[str], metas: list[dict], matrix: np.ndarray) -> None:
        self._coll = coll
        self.ids, self.docs, self.metas = ids, docs, metas
        self._m = matrix  # float64, rows normalised once; a zero row stays zero so its score is 0
        self._masks: dict[str, np.ndarray] = {}
        self.load_seconds = 0.0
        self.search_seconds = 0.0

    @classmethod
    def load(cls, coll) -> "ExactIndex":
        t0 = time.perf_counter()
        got = coll.get(include=["embeddings", "metadatas", "documents"])
        ids = [str(i) for i in got["ids"]]
        emb = got["embeddings"]
        if len(ids) == 0 or emb is None:
            matrix = np.zeros((0, 0))
        else:
            matrix = np.asarray(emb, dtype=np.float64)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix = np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)
        self = cls(coll, ids, list(got["documents"] if len(ids) else []), [dict(m or {}) for m in (got["metadatas"] if len(ids) else [])], matrix)
        self.load_seconds = time.perf_counter() - t0
        return self

    def __len__(self) -> int:
        return len(self.ids)

    def _allowed(self, where) -> np.ndarray:
        key = json.dumps(where, sort_keys=True)
        if key not in self._masks:
            if where is None:
                mask = np.ones(len(self.ids), dtype=bool)
            else:
                keep = set(self._coll.get(where=where, include=[])["ids"])  # Chroma's own filter: every operator, $ne included
                mask = np.fromiter((i in keep for i in self.ids), dtype=bool, count=len(self.ids))
            self._masks[key] = mask
        return self._masks[key]

    def search(self, query_vec, k: int, where) -> list[Hit]:
        t0 = time.perf_counter()
        try:
            if not len(self.ids):
                return []
            q = np.asarray(query_vec, dtype=np.float64)
            n = np.linalg.norm(q)
            if n > 0:
                q = q / n
            scores = self._m @ q
            scores = np.where(self._allowed(where), scores, -np.inf)
            order = np.argsort(-scores, kind="stable")[: max(1, int(k))]  # stable: ties break by stored order
            return [
                hit_from_record(self.ids[i], self.docs[i], self.metas[i], round(float(scores[i]), 4))
                for i in order
                if np.isfinite(scores[i])
            ]
        finally:
            self.search_seconds += time.perf_counter() - t0
