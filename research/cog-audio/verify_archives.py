"""Verify exact recovered originals; never count missing evidence as a pass."""
import argparse, hashlib, json, pathlib, zipfile
p = argparse.ArgumentParser()
p.add_argument("directory", type=pathlib.Path)
a = p.parse_args()
index = json.loads(pathlib.Path(__file__).with_name("archive-index.json").read_text())
for row in index["archives"]:
    f = a.directory / row["name"]
    assert f.is_file(), f"Missing {f}"
    assert f.stat().st_size == row["bytes"], f"Size mismatch {f}"
    with f.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"], f"Hash mismatch {f}"
    with zipfile.ZipFile(f) as z:
        assert len(z.namelist()) == row["entries"]
        assert z.testzip() is None
    print("VERIFIED", f.name, row["sha256"], flush=True)
