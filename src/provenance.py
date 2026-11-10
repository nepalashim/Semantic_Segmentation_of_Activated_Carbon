"""Record which code produced a result.

Stores the git commit, whether src/ differed from it, and a hash of the src modules loaded by the
running program. The hash lets a run made from uncommitted code be matched to the commit that
later contains the same files. It is computed once per process (call `code_version()` at program
start), so later edits on disk during a long run do not change what is recorded.
"""

import functools
import hashlib
import subprocess
import sys
from pathlib import Path

from src.data import PROJECT_ROOT

SRC_DIR = (PROJECT_ROOT / "src").resolve()


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


@functools.cache
def code_version() -> dict:
    files = sorted({Path(m.__file__).resolve() for m in list(sys.modules.values())
                    if getattr(m, "__file__", None) and Path(m.__file__).resolve().parent == SRC_DIR})
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode() + path.read_bytes().replace(b"\r\n", b"\n"))
    return {
        "commit": _git("rev-parse", "HEAD") or None,
        "src_modified_since_commit": bool(_git("status", "--porcelain", "--", "src")),
        "src_files": [p.name for p in files],
        "src_sha256": digest.hexdigest()[:16],
    }
