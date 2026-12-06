"""Create trainer-ready manifests and verified JPEGs from the corpus release."""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def materialize(release, archive, dest):
    report = json.loads((release/"corpus-report.json").read_text())
    info = report["archives"]["train2017"]
    if ("bytes" in info and archive.stat().st_size != info["bytes"]) or (info.get("sha256") and sha256(archive) != info["sha256"]):
        raise ValueError("archive differs from the scanned train2017.zip")
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        root = Path(temp)/"corpus"
        (root/"train2017").mkdir(parents=True)
        with zipfile.ZipFile(archive) as images:
            for split in ("train","dev"):
                compressed = release/(split+".jsonl.gz")
                info = report["splits"][split]
                if sha256(compressed) != info["compressed_sha256"]:
                    raise ValueError("compressed manifest mismatch")
                last = None
                manifest = root/(split+".jsonl")
                with gzip.open(compressed,"rb") as inp, manifest.open("wb") as out:
                    for line in inp:
                        row = json.loads(line)
                        name = row["image"]
                        if name != last:
                            filename = Path(name)
                            if filename.parent != Path("train2017") or not filename.stem.isdecimal() or filename.suffix != ".jpg":
                                raise ValueError("invalid image member")
                            data = images.read(name)
                            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                                raise ValueError("JPEG hash mismatch: "+name)
                            (root/name).write_bytes(data)
                            last = name
                        out.write(line)
                if sha256(manifest) != info["manifest_sha256"]:
                    raise ValueError("expanded manifest mismatch")
        shutil.copy2(release/"corpus-report.json", root/"corpus-report.json")
        os.rename(root,dest)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("release",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    materialize(args.release,args.archive,args.destination)
