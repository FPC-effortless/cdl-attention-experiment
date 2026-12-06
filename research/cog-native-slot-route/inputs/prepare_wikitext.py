"""Reconstruct article boundaries from the publisher's pinned WikiText-103 parquet."""
import argparse, collections, hashlib, json, re
from pathlib import Path
import pyarrow.parquet as pq
from tokenizers import Tokenizer

REV="b08601e04326c79dfdd32d625aee71d232d685c3"
BASE=f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REV}/wikitext-103-raw-v1/"
TOKENIZER_SHA="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
SPLITS={"train":("train-00000-of-00002.parquet","train-00001-of-00002.parquet"),
        "dev":("validation-00000-of-00001.parquet",)}
HEADING=re.compile(r"^\s*=\s+([^=\n]+?)\s+=\s*$")
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def norm(x):
    return " ".join(x.casefold().split())
def hx(x):
    return hashlib.sha256(x.encode("utf8")).hexdigest()
def rows(source,parts):
    for n in parts:
        for batch in pq.ParquetFile(source/n).iter_batches(columns=["text"],batch_size=4096):
            yield from batch.column(0).to_pylist()
def docs(lines):
    title=None; paragraphs=[]
    for row in lines:
        m=HEADING.fullmatch(row)
        if m:
            if title is not None and any(p.strip() for p in paragraphs):
                yield title,"".join(paragraphs)
            title=m[1].strip()
            paragraphs=[row if row.endswith("\n") else row+"\n"]
        elif title is not None:
            paragraphs.append(row if row.endswith("\n") else row+"\n")
        elif row.strip():
            raise ValueError("non-empty text before first article heading")
    if title is not None and any(p.strip() for p in paragraphs):
        yield title,"".join(paragraphs)
def paragraph_fingerprints(text):
    for p in text.splitlines():
        nu=norm(p)
        if len(nu.split())>=30:yield hx(nu)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path);p.add_argument("tokenizer",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    if digest(a.tokenizer)!=TOKENIZER_SHA:raise ValueError("unexpected tokenizer")
    tok=Tokenizer.from_file(str(a.tokenizer))
    # Fixed official dev, never accessed for model scores during staging.
    rawdev=list(docs(rows(a.source,SPLITS["dev"])))
    dev_title={hx(norm(t)) for t,_ in rawdev}
    dev_text={hx(norm(x)) for _,x in rawdev}
    dev_para={h for _,x in rawdev for h in paragraph_fingerprints(x)}
    assert len(dev_title)==len(rawdev)==len(dev_text)>0
    a.out.mkdir(parents=True,exist_ok=False)
    report={"source_revision":REV,"input_files":{},"tokenizer":"gpt2","tokenizer_sha256":TOKENIZER_SHA,
            "document_split_provenance":"Official WikiText-103 raw train and validation, original top-level article boundaries, with train-only exclusion of shared titles, normalized document duplicates and any exact normalized paragraph of 30+ words shared with validation. Official test not fetched; fuzzy near-duplicates and checkpoint-pretraining overlap remain unverified."}
    for split,parts in SPLITS.items():
        for part in parts:report["input_files"][part]={"url":BASE+part,"sha256":digest(a.source/part)}
        seen_title=set(); seen_text=set(); counts=collections.Counter()
        target=a.out/(split+".jsonl")
        with target.open("w") as out:
            for title,text in (rawdev if split=="dev" else docs(rows(a.source,parts))):
                counts["parsed_articles"]+=1
                tid,txt=hx(norm(title)),hx(norm(text))
                if tid in seen_title or txt in seen_text:
                    counts["within_split_duplicate"]+=1;continue
                if split=="train" and (tid in dev_title or txt in dev_text or any(ph in dev_para for ph in paragraph_fingerprints(text))):
                    counts["cross_split_overlap_excluded"]+=1;continue
                seen_title.add(tid);seen_text.add(txt)
                out.write(json.dumps({"id":"wiki:"+tid,"text":text},ensure_ascii=False,separators=(",",":"))+"\n")
                counts["saved_articles"]+=1
                if split=="dev":
                    n=len(tok.encode(text).ids)
                    for length in (128,256,512,1024):counts[f"articles_gt_{length}_tokens"]+=n>length
        report[split]={"sha256":digest(target),**counts}
    if report["dev"]["articles_gt_256_tokens"]<50 or report["train"]["saved_articles"]<1000:
        raise RuntimeError("corpus lacks coverage required by native runner")
    (a.out/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
