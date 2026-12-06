"""Build COCO caption-calibration manifests after both byte scans finish."""
import argparse
import gzip
import hashlib
import json
import sqlite3
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def main(annotations, scans, out):
    out.mkdir(exist_ok=True, parents=True)
    def archive_info(s):
        full=scans / (s + "-archive.json")
        return json.loads((full if full.exists() else scans / (s + "-partial.json")).read_text())
    archives = {s: archive_info(s)
                for s in ["train2017", "val2017"]}
    tables = {}
    with zipfile.ZipFile(annotations) as archive:
        for name in archives:
            with archive.open(f"annotations/captions_{name}.json") as fp:
                tables[name] = json.load(fp)
    metadata = {r["id"]: r for r in tables["train2017"]["images"]}
    protected = {r["id"] for r in tables["val2017"]["images"]}
    counts = {"official_val_ids": len(protected)}
    src = {}
    for name in ["val", "test"]:
        f = scans / f"karpathy_{name}.json"
        ids = {int(Path(r["image"]).stem.split("_")[-1]) for r in json.loads(f.read_text())}
        counts["karpathy_" + name + "_ids"] = len(ids)
        counts["karpathy_" + name + "_ids_in_official_train"] = len(ids & metadata.keys())
        protected.update(ids)
        src[name] = dict(sha256=digest(f), url=f"https://storage.googleapis.com/sfr-vision-language-research/datasets/coco_karpathy_{name}.json")
    protected.update([57870, 384029, 222016])
    blocked_pixels = set()
    for name in archives:
        with sqlite3.connect(scans / (name + ".sqlite")) as db:
            actual = {row[0] for row in db.execute("SELECT id FROM image")}
            expected = {r["id"] for r in tables[name]["images"]}
            missing = expected - actual
            counts[name + "_unscanned_images"] = len(missing)
            counts[name + "_protected_ids_without_pixel_check"] = len(missing & protected)
            if actual - expected or len(actual) != archives[name]["images"] or (missing and archives[name].get("scan_complete",True)):
                raise ValueError(f"scanned image identities disagree with {name} annotations")
            blocked_pixels.update(pixel for i, pixel in db.execute("SELECT id,pixels FROM image") if i in protected)
    caps = defaultdict(list)
    for row in tables["train2017"]["annotations"]:
        caps[row["image_id"]].append((row["id"], row["caption"]))
    if caps.keys() != metadata.keys():
        raise ValueError("caption coverage mismatch")
    licenses = {r["id"]:r for r in tables["train2017"]["licenses"]}
    stats = {s:Counter() for s in ["train", "dev"]}
    rights = {s:Counter() for s in stats}
    removed = Counter()
    used_pixels = set()
    manifest_hashes = {s:hashlib.sha256() for s in stats}
    with ExitStack() as stack:
        writers = {s:stack.enter_context(gzip.GzipFile(str(out / (s + ".jsonl.gz")), "wb", compresslevel=6, mtime=0)) for s in stats}
        db = stack.enter_context(sqlite3.connect(scans / "train2017.sqlite"))
        for i, sha, pixels, w, h, nbytes in db.execute("SELECT * FROM image ORDER BY id"):
            m = metadata[i]
            if (w, h) != (m["width"], m["height"]):
                raise ValueError(f"geometry mismatch {i}")
            if i in protected:
                removed["protected_id_images"] += 1
                continue
            if pixels in blocked_pixels:
                removed["protected_pixel_alias_images"] += 1
                continue
            if pixels in used_pixels:
                removed["duplicate_pixel_images"] += 1
                continue
            used_pixels.add(pixels)
            split = "dev" if int(pixels[:16],16) % 100 == 0 else "train"
            seen = set()
            for cid, cap in sorted(caps[i]):
                if not cap.strip() or cap in seen:
                    removed["empty_or_exact_repeat_caption_rows_on_retained_images"] += 1
                    continue
                seen.add(cap)
                record = dict(image="train2017/" + m["file_name"], caption=cap, sha256=sha,
                              source="COCO 2017 captions", source_id=f"{i}/{cid}",
                              license=licenses[m["license"]]["name"], license_id=m["license"],
                              flickr_url=m["flickr_url"], pixel_sha256=pixels)
                raw = (json.dumps(record, ensure_ascii=False, separators=(",",":")) + "\n").encode()
                writers[split].write(raw)
                manifest_hashes[split].update(raw)
                stats[split]["caption_rows"] += 1
                stats[split]["caption_utf8_bytes"] += len(cap.encode())
            if not seen:
                raise ValueError(f"no usable captions for image {i}")
            stats[split]["unique_images"] += 1
            stats[split]["encoded_image_bytes"] += nbytes
            rights[split][m["license"]] += 1
    report = dict(scope="Source-addressed real COCO caption calibration corpus. Image archives are distributed upstream.",
        source_annotations=dict(sha256=digest(annotations),url="https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"),
        archives=archives, karpathy_sources=src, official_train_caption_rows=len(tables["train2017"]["annotations"]),
        protected_counts=counts, excluded=dict(removed), splits={s:dict(stats[s], manifest_sha256=v.hexdigest(),
        compressed_sha256=digest(out / (s+".jsonl.gz")),images_by_license=dict(rights[s])) for s,v in manifest_hashes.items()},
        licenses=licenses, split_rule="After exclusions, sort by numeric image ID, retain first exact RGB pixel identity, assign dev if first 64 bits of dimension-prefixed RGB SHA-256 modulo 100 equal zero.",
        limits=["No approximate visual deduplication or cross-benchmark review beyond named COCO splits.",
                "Image license fields preserve source metadata. Usage rights and planned deployment require separate review.",
                "All captions of one image share a split. Caption-row counts exceed independent visual examples.",
                "This corpus supports real-data calibration. No training-budget adequacy or foundation pretraining claim."])
    (out / "corpus-report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(stats),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("annotations",type=Path)
    p.add_argument("scans",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    main(a.annotations,a.scans,a.out)
