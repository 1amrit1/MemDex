"""MemDex's licence is stated in three places and they must agree: LICENSE, pyproject.toml and README.md (runbook 4.9 D7)."""

import hashlib
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# ASOH's choice of SPDX id (runbook 4.9 D7). Changing it means changing pyproject.toml and README.md too.
LICENCE_ID = "AGPL-3.0-or-later"
# https://www.gnu.org/licenses/agpl-3.0.txt as fetched 2026-11-29: 661 lines, 34,523 bytes, LF line endings.
AGPL_3_0_SHA256 = "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0"


def test_licence_file_is_the_verbatim_agpl_3_0_text():
    data = (REPO / "LICENSE").read_bytes().replace(b"\r\n", b"\n")  # a CRLF checkout is the same text
    assert len(data) == 34523
    assert hashlib.sha256(data).hexdigest() == AGPL_3_0_SHA256


def test_pyproject_declares_the_same_licence():
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["license"] == LICENCE_ID
    assert project["license-files"] == ["LICENSE"]
    assert not any(c.startswith("License ::") for c in project.get("classifiers", []))  # PEP 639: never both


def test_readme_licence_section_names_the_licence_and_the_file():
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Licence", 1)[1].split("\n## ", 1)[0]
    assert f"`{LICENCE_ID}`" in section and "LICENSE" in section
    assert "Not yet chosen" not in readme
