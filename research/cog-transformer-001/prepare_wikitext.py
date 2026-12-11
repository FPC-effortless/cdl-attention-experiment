"""Export official WikiText-103 raw splits, preserving article boundaries."""
import argparse, hashlib, json, re
from pathlib import Path

REV="00aa25585682d4957f9e86edc73f59be7419af99"
REPO="Salesforce/wikitext"
FILES={"train":["train-00000-of-00002.parquet","train-00001-of-00002.parquet"],"validation":["validation-00000-of-00001.parquet"],"test":["test-00000-of-00001.parquet"]}
HEADING=re.compile(r"^\s*=\s+[^=\n]+?\s+=\s*$")

def articles(rows):
    current=[]
    for text in rows:
        for line in text.splitlines(keepends=True):
            if HEADING.fullmatch(line.strip()):
                if current and "".join(current).strip(): yield "".join(current)
                current=[]
            if current or line.strip(): current.append(line if line.endswith("\n") else line+"\n")
    if current and "".join(current).strip(): yield "".join(current)

def sha(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def export(out,splits):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest={"source":REPO,"revision":REV,"normalization":"preserve line text, add terminal newline when absent; conservative level-one-heading segments may over-split articles","splits":{}}
    seen=set();seen_titles=set()
    # Reserve held-out articles before admitting training data.
    for split in (s for s in ("test","validation","train") if s in splits):
        paths=[Path(hf_hub_download(REPO,"wikitext-103-raw-v1/"+name,repo_type="dataset",revision=REV)) for name in FILES[split]]
        def rows():
            for path in paths:
                for batch in pq.ParquetFile(path).iter_batches(columns=["text"],batch_size=8192):
                    yield from batch.column(0).to_pylist()
        path=out/(split+".jsonl");tmp=path.with_suffix(".tmp")
        n=nb=dupes=0;own=set();own_titles=set();overlap=0;raw_count=0
        with tmp.open("w",encoding="utf-8") as f:
            for doc in articles(rows()):
                raw_count+=1;raw=doc.encode("utf-8");h=hashlib.sha256(" ".join(doc.split()).encode("utf-8")).hexdigest()
                title=" ".join(doc.splitlines()[0].strip().strip("=").casefold().split())
                if h in own or title in own_titles:dupes+=1;continue
                if h in seen or title in seen_titles:overlap+=1;continue
                own.add(h);own_titles.add(title);n+=1;nb+=len(raw)
                f.write(json.dumps({"text":doc},ensure_ascii=False)+"\n")
        expected={"train":28475,"validation":60,"test":60}[split]
        if not expected<=raw_count<=expected*1.05:raise ValueError(f"candidate boundary count outside conservative range: {split} {raw_count}, official {expected}")
        tmp.replace(path);seen.update(own);seen_titles.update(own_titles)
        manifest["splits"][split]={"official_articles":expected,"candidate_segments":raw_count,"documents":n,"utf8_bytes":nb,"within_split_duplicates":dupes,"cross_split_title_or_normalized_duplicates_excluded":overlap,"jsonl_sha256":sha(path),"source_files":{p.name:sha(p) for p in paths}}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True)
    p.add_argument("--splits",nargs="+",choices=list(FILES),default=list(FILES))
    a=p.parse_args();export(a.out,a.splits)
