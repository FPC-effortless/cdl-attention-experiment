"""Exact block residency and deterministic matched curriculum for real HotpotQA."""
import argparse,collections,hashlib,json,random
from pathlib import Path
from prepare_hotpot import sha
def read(p):
    with open(p) as f:
        for line in f:yield json.loads(line)
def classify(case,block=64,recent=8,archive=32):
    p=len(case["prompt"].encode())-1
    current=p//block
    local=max(0,current-recent)
    oldest=max(0,local-archive)
    spans=[]
    for doc,sid,s,e in case["support_spans"]:
        if not 0<=s<e<=p+1:raise ValueError("invalid support span")
        blocks=set(range(s//block,(e-1)//block+1))
        spans.append({"doc":doc,"sentence":sid,"local":len([x for x in blocks if x>=local]),"archive":len([x for x in blocks if oldest<=x<local]),"evicted":len([x for x in blocks if x<oldest])})
    if not spans:raise ValueError("missing spans")
    by_doc={d:[s for s in spans if s["doc"]==d] for d in case["support"]}
    if any(not x for x in by_doc.values()):raise ValueError("missing supporting doc")
    all_reachable=all(not s["evicted"] for s in spans)
    any_full_per_doc=all(any(not s["evicted"] for s in ss) for ss in by_doc.values())
    archive_only=all_reachable and all(not s["local"] for s in spans)
    return {"stratum":"in_horizon" if all_reachable else "out_of_horizon","fine_stratum":("out_of_horizon" if not all_reachable else "archive_only" if archive_only else "local_only" if all(not s["archive"] and not s["evicted"] for s in spans) else "cross_boundary"),"all_annotated_sentences_reachable":all_reachable,"each_doc_has_reachable_support_sentence":any_full_per_doc,"archive_only":archive_only,"any_full_sentence_evicted":any(not s["local"] and not s["archive"] for s in spans),"any_support_block_evicted":not all_reachable,"local_only":all(not s["archive"] and not s["evicted"] for s in spans),"approx_out":any(p+1-e>2624 for _,_,s,e in case["support_spans"]),"spans":spans}
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--out",required=True);p.add_argument("--per-stratum",type=int,default=1000);a=p.parse_args()
    root=Path(a.data);out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    receipt={"scope":"physical original support sentence byte-block eligibility at final prompt byte, not proof of semantic availability","geometry":{"block":64,"recent":8,"archive":32},"splits":{}}
    pools=collections.defaultdict(list)
    for split in ("validation","train"):
        c=collections.Counter();src=root/(split+".jsonl")
        with (out/(split+"-residency.jsonl")).open("w") as f:
            for row in read(src):
                x=classify(row);c["n"]+=1;c[x["stratum"]]+=1;c[x["stratum"]+"_"+row["type"]]+=1
                for k in ("archive_only","local_only","each_doc_has_reachable_support_sentence","any_full_sentence_evicted","approx_out"):c[k]+=int(x[k])
                c["approx_disagrees"]+=int(x["approx_out"]!=x["any_support_block_evicted"])
                f.write(json.dumps({"id":row["id"],**x})+"\n")
                if split=="train":pools[x["fine_stratum"]].append((row,x))
        receipt["splits"][split]={"counts":dict(c),"source_sha256":sha(src)}
        print(json.dumps({"split":split,**dict(c)}),flush=True)
    chosen=[]
    if a.per_stratum!=1000:raise ValueError("frozen 012 curriculum requires 1000 per coarse stratum")
    quotas={"archive_only":550,"cross_boundary":425,"local_only":25,"out_of_horizon":1000}
    for i,(k,n) in enumerate(quotas.items()):
        rng=random.Random(1200+i)
        chosen.extend(rng.sample(pools[k],n))
    random.Random(1212).shuffle(chosen)
    panel=out/"pilot-train.jsonl"
    with panel.open("w") as f:
        for row,x in chosen:f.write(json.dumps(row|{"residency_stratum":x["stratum"]},ensure_ascii=False)+"\n")
    receipt["pilot"]={"count":len(chosen),"counts":dict(collections.Counter(x["stratum"] for _,x in chosen)),"fine_counts":dict(collections.Counter(x["fine_stratum"] for _,x in chosen)),"bytes":sum(r["bytes"] for r,_ in chosen),"input_target_bytes":sum(r["bytes"]-1 for r,_ in chosen),"target_bytes":sum(len(r["target"].encode()) for r,_ in chosen),"sha256":sha(panel),"seed":1200}
    print(json.dumps({"pilot":receipt["pilot"]}),flush=True)
    (out/"manifest.json").write_text(json.dumps(receipt,indent=2))
if __name__=="__main__":main()
