"""Independently replay manifests against original COCO annotations and pixel identities."""
import argparse
import gzip
import hashlib
import json
import sqlite3
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path


def verify(root, scans, annotations):
    report = json.loads((root/"corpus-report.json").read_text())
    with zipfile.ZipFile(annotations) as z:
        gold=json.loads(z.read("annotations/captions_train2017.json"))
    captions={a["id"]:(a["image_id"],a["caption"]) for a in gold["annotations"]}
    index={}
    protected=set()
    for split in ("train2017","val2017"):
        with sqlite3.connect(scans/(split+".sqlite")) as db:
            for i,sha,pixel in db.execute("select id,sha,pixels from image"):
                if split=="train2017":
                    index[i]=(sha,pixel)
                else:
                    protected.add(pixel)
    blocked_ids={57870,384029,222016}
    for split in ("val","test"):
        rows=json.loads((scans/f"karpathy_{split}.json").read_text())
        blocked_ids.update(int(Path(a["image"]).stem[-12:]) for a in rows)
    protected.update(index[i][1] for i in blocked_ids if i in index)
    seen_caption_ids=set()
    split_pixels={}
    stats={}
    train_text=set()
    dev_matches=0
    dev_matching_text=set()
    for split in ("train","dev"):
        pixels=set()
        ids=set()
        sha=hashlib.sha256()
        exposure=Counter()
        with gzip.open(root/(split+".jsonl.gz"),"rb") as f:
            for line in f:
                sha.update(line)
                r=json.loads(line)
                i,cid=map(int,r["source_id"].split("/"))
                assert cid not in seen_caption_ids and captions[cid]==(i,r["caption"])
                assert i not in blocked_ids and r["pixel_sha256"] not in protected
                assert (r["sha256"],r["pixel_sha256"])==index[i]
                assert r["image"]==f"train2017/{i:012}.jpg"
                seen_caption_ids.add(cid)
                pixels.add(r["pixel_sha256"])
                ids.add(i)
                cap=r["caption"].encode()
                used=cap[:128].decode(errors="ignore").encode()
                exposure["rows"]+=1
                exposure["raw_bytes"]+=len(cap)
                exposure["truncated_rows_at_128_bytes"]+=int(len(used)<len(cap))
                exposure["native_targets_at_128_bytes_including_eos"]+=len(used)+1
                canonical=" ".join(unicodedata.normalize("NFKC",r["caption"]).casefold().split())
                if split=="train":
                    train_text.add(canonical)
                elif canonical in train_text:
                    dev_matches+=1
                    dev_matching_text.add(canonical)
        info=report["splits"][split]
        assert sha.hexdigest()==info["manifest_sha256"]
        assert len(ids)==len(pixels)==info["unique_images"]
        assert exposure["rows"]==info["caption_rows"] and exposure["raw_bytes"]==info["caption_utf8_bytes"]
        split_pixels[split]=pixels
        stats[split]=exposure
    assert not split_pixels["train"] & split_pixels["dev"]
    result=dict(independent_manifest_verification="passed", exposure=stats,
                checked_protected_pixel_overlap=0,train_dev_exact_pixel_overlap=0,
                dev_rows_with_normalized_caption_present_in_train=dev_matches,
                distinct_matching_normalized_dev_captions=len(dev_matching_text),
                text_normalization="Unicode NFKC, casefold and collapse whitespace. Generic descriptions can recur for distinct images.")
    (root/"verification.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for arg in ["root","scans","annotations"]:
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    verify(a.root,a.scans,a.annotations)
