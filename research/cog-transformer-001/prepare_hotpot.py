"""Pinned HotpotQA distractor corpus and full-panel evidence-selection baseline.
No gold support labels used in prompts or lexical prediction. Official dev reserved.
"""
import argparse,collections,hashlib,json,math,random,re
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import HfApi,hf_hub_download

REPO="hotpotqa/hotpot_qa"
REV="a8af52d40ca73810f304ad1aa28b0cbb518f37de"
TOKEN=re.compile(r"[a-z0-9]+")
def sha(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def tokens(s):return TOKEN.findall(s.lower())
def norm(s):return " ".join(tokens(s))
def as_pairs(v,a,b):
    if isinstance(v,dict):return list(zip(v[a],v[b],strict=True))
    return [(x[a],x[b]) for x in v]
def format_case(r):
    docs=as_pairs(r["context"],"title","sentences")
    facts=as_pairs(r["supporting_facts"],"title","sent_id")
    titles=[x[0] for x in docs]
    if len(set(titles))!=len(titles) or any(t not in titles or not 0<=i<len(docs[titles.index(t)][1]) for t,i in facts):
        return None,"invalid_support_or_duplicate_title"
    # Gold support annotations are used only as targets.
    seed=int(hashlib.sha256(r["id"].encode()).hexdigest()[:16],16)
    random.Random(seed).shuffle(docs)
    titles=[x[0] for x in docs]
    pieces=[];ranges=[];cursor=0
    for j,(title,sentences) in enumerate(docs):
        header=f"[{j:02d}] {title}\n"
        pieces.append(header);cursor+=len(header.encode())
        for i,sentence in enumerate(sentences):
            line=sentence.strip()+"\n"
            start=cursor;cursor+=len(line.encode());pieces.append(line)
            if (title,i) in facts:ranges.append([j,i,start,cursor])
        pieces.append("\n");cursor+=1
    prompt="".join(pieces)+"Question: "+r["question"].strip()+"\nEvidence: "
    support=sorted({titles.index(t) for t,_ in facts})
    answer=" ".join(r["answer"].split())
    target=",".join(f"{i:02d}" for i in support)+"\nAnswer: "+answer+"\n"
    if not support or not answer:return None,"empty_target"
    return {"id":r["id"],"type":r["type"],"level":r["level"],"question":r["question"],"answer":answer,"titles":titles,"docs":[" ".join(s) for _,s in docs],"support":support,"support_spans":ranges,"prompt":prompt,"target":target,"bytes":len((prompt+target).encode())},None

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--max-bytes",type=int,default=8192);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    files=HfApi().list_repo_files(REPO,repo_type="dataset",revision=REV)
    stats={};seen_ids=set();seen_questions=set()
    # Reserve official validation first; remove exact normalized question overlap from train.
    for split,expected in (("validation",7405),("train",90447)):
        paths=sorted(x for x in files if x.startswith("distractor/"+split+"-") and x.endswith(".parquet"))
        if not paths:raise RuntimeError("missing pinned split")
        count=collections.Counter();lengths=[];source=[];seen_split_ids=set()
        dest=out/(split+".jsonl")
        with dest.open("w",encoding="utf-8") as f:
            for file in paths:
                local=hf_hub_download(REPO,file,repo_type="dataset",revision=REV)
                source.append({"path":file,"sha256":sha(local)})
                for batch in pq.ParquetFile(local).iter_batches(batch_size=128):
                    for r in batch.to_pylist():
                        count["source_rows"]+=1
                        if r["id"] in seen_split_ids:raise ValueError("duplicate source ID")
                        seen_split_ids.add(r["id"])
                        key=norm(r["question"])
                        if r["id"] in seen_ids or key in seen_questions:
                            count["exact_question_or_id_overlap"]+=1;continue
                        c,reason=format_case(r)
                        if c is None:count[reason]+=1;continue
                        lengths.append(c["bytes"])
                        if c["bytes"]>a.max_bytes:count["too_long_untruncated"]+=1;continue
                        count["kept"]+=1;count["type_"+c["type"]]+=1
                        count["two_or_more_support_docs"]+=int(len(c["support"])>=2)
                        count["all_support_beyond_512"]+=int(all(len(c["prompt"].encode())-e>576 for _,_,s,e in c["support_spans"]))
                        count["any_support_beyond_2624"]+=int(any(len(c["prompt"].encode())-e>2624 for _,_,s,e in c["support_spans"]))
                        f.write(json.dumps(c,ensure_ascii=False)+"\n")
                        seen_ids.add(r["id"]);seen_questions.add(key)
        if count["source_rows"]!=expected:raise ValueError(f"unexpected {split} rows: {count}")
        lengths.sort()
        stats[split]={"counts":dict(count),"median_untruncated_bytes":lengths[len(lengths)//2],"files":source,"jsonl_sha256":sha(dest)}
        print(json.dumps({"split":split,**stats[split]}),flush=True)
    (out/"manifest.json").write_text(json.dumps({"dataset":REPO,"revision":REV,"license":"CC BY-SA 4.0","scope":"filtered distractor subset, complete passages, no label-conditioned truncation; exact question dedup only","max_bytes":a.max_bytes,"splits":stats},indent=2))
if __name__=="__main__":main()
