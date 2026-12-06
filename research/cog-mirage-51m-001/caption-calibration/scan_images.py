"""Scan official COCO ZIPs without keeping a second 19 GB copy on disk."""
import argparse
import hashlib
import io
import json
import sqlite3
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image
from stream_unzip import stream_unzip

BASE = "https://s3.amazonaws.com/images.cocodataset.org/zips/"


def ranges(url, size, etag):
    block = 32 * 1024**2
    def fetch(start):
        stop = min(size, start + block) - 1
        expected = f"bytes {start}-{stop}/{size}"
        for attempt in range(5):
            try:
                req = Request(f"{url}?offset={start}", headers={
                    "Range": f"bytes={start}-{stop}", "If-Match": etag})
                with urlopen(req, timeout=120) as res:
                    if res.headers.get("Content-Range") != expected or res.headers.get("ETag") != etag:
                        raise ValueError("source range or archive identity changed")
                    data = res.read(stop - start + 2)
                    if len(data) != stop - start + 1:
                        raise IOError("incomplete range")
                    return data
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = deque()
        for start in range(0, size, block):
            pending.append(pool.submit(fetch, start))
            if len(pending) >= 6:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


def scan(split, output):
    url = BASE + split + ".zip"
    with urlopen(Request(url, method="HEAD"), timeout=60) as res:
        size, etag = int(res.headers["Content-Length"]), res.headers["ETag"]
    archive = hashlib.sha256()
    consumed = 0
    def chunks():
        nonlocal consumed
        for block in ranges(url, size, etag):
            archive.update(block)
            consumed += len(block)
            yield block
    stream = chunks()
    db = sqlite3.connect(output / (split + ".sqlite"))
    db.execute("CREATE TABLE IF NOT EXISTS image (id INTEGER PRIMARY KEY, sha TEXT, pixels TEXT, w INT, h INT, bytes INT)")
    count = 0
    for name, _, parts in stream_unzip(stream):
        data = b"".join(parts)
        filename = name.decode()
        if not filename.endswith(".jpg"):
            continue
        image_id = int(Path(filename).stem)
        with Image.open(io.BytesIO(data)) as image:
            rgb = image.convert("RGB")
            w, h = rgb.size
            pixels = hashlib.sha256(f"{w}x{h}:RGB:".encode() + rgb.tobytes()).hexdigest()
        db.execute("INSERT OR REPLACE INTO image VALUES (?,?,?,?,?,?)",
                   (image_id, hashlib.sha256(data).hexdigest(), pixels, w, h, len(data)))
        count += 1
        if count % 2000 == 0:
            db.commit()
            print(split, count, flush=True)
    for _ in stream:
        pass
    db.commit()
    if consumed != size or count != db.execute("SELECT COUNT(*) FROM image").fetchone()[0]:
        raise ValueError("incomplete scan or duplicate image ID")
    db.close()
    (output / (split + "-archive.json")).write_text(json.dumps(dict(
        url=url, etag=etag, bytes=size, sha256=archive.hexdigest(), images=count), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["train2017", "val2017"])
    p.add_argument("output", type=Path)
    args = p.parse_args()
    scan(args.split, args.output)
