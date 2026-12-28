"""Copy the SceneLang package into scripts/vendor/ from a local git checkout, recording commit and hashes.

Usage: python3 tools/vendor_scenelang.py /path/to/scenelang-checkout

Never edit the copy by hand: change SceneLang in its own repository and run this again.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

SOURCE = "https://github.com/Nycollas047/scenelang-linguagem-de-cena-"
TARGET = Path(__file__).resolve().parent.parent / "scripts" / "vendor"


def main(checkout: str) -> int:
    repo = Path(checkout).resolve()
    git = ["git", "-C", str(repo)]
    if subprocess.run([*git, "status", "--porcelain", "--", "scenelang", "LICENSE"], capture_output=True, text=True, check=True).stdout.strip():
        print("The SceneLang checkout has local changes: commit them first, so the copy matches a commit.", file=sys.stderr)
        return 1
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    tracked = subprocess.run([*git, "ls-files", "--", "scenelang"], capture_output=True, text=True, check=True).stdout.split()
    shutil.rmtree(TARGET, ignore_errors=True)
    hashes = {}
    for name in sorted(tracked):
        out = TARGET / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes((repo / name).read_bytes())
        hashes[name] = hashlib.sha256(out.read_bytes()).hexdigest()
    (TARGET / "SCENELANG_LICENSE").write_bytes((repo / "LICENSE").read_bytes())
    record = {"source": SOURCE, "commit": commit, "license": "MIT", "files": hashes}
    (TARGET / "VENDORED.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{len(hashes)} files from {commit[:7]} -> {TARGET}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    raise SystemExit(main(sys.argv[1]))
