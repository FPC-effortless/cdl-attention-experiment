"""Exact Git blob identity preflight for frozen 021 training/data/control sources."""
from __future__ import annotations
import hashlib
from pathlib import Path

# Git blob SHAs fetched at immutable 021 revision 30c78e181d5de60c13d2c7fa3d92ef2beab8993a.
EXPECTED = {
    "data.py": "42b811776cff3935ff836f04a4476171e2f0c515",
    "models.py": "9b2d915705d8da226fd5821163d612118a766da2",
    "train.py": "512905f06a5aab2c331e3e094b19fe71ffdea9ed",
}

def git_blob_sha(path):
    data = Path(path).read_bytes()
    blob = b"blob " + str(len(data)).encode("ascii") + b"\0" + data
    return hashlib.sha1(blob).hexdigest()

def assert_pins(folder):
    folder = Path(folder)
    checked = {}
    for filename, expected in EXPECTED.items():
        path = folder / filename
        if not path.is_file():
            raise RuntimeError(f"Missing pinned 021 file: {filename}")
        actual = git_blob_sha(path)
        if actual != expected:
            raise RuntimeError(f"021 source drift detected: {filename}, got {actual}")
        checked[filename] = actual
    return checked
