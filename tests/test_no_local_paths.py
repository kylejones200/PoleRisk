"""No file in the repository may point at a folder on someone's own computer."""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# Written in pieces so this file does not match itself.
HOME = re.compile(r"/(?:Us" + r"ers|ho" + r"me)/[\w.-]+/|[A-Za-z]:\\+Us" + r"ers\\")


def test_no_local_paths():
    try:
        names = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    found = []
    for name in filter(None, names.decode().split("\0")):
        path = ROOT / name
        if path.is_file():
            for i, line in enumerate(path.read_text("utf-8", errors="ignore").splitlines(), 1):
                if HOME.search(line):
                    found.append(f"{name} line {i}")
    assert not found, found
