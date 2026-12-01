"""Replay the actual acquired bytes, compile a non-admitted candidate pack,
and create a separate withheld language panel. Never access official TEST.
Public artifacts contain checksums and aggregates only.
"""
import argparse,collections,hashlib,json,shutil,tempfile
from pathlib import Path
import numpy as np
from acquire_candidate import acquire,digest
from corpus import read,write,sha,require,compile_pack,verify_pack

def partition(candidate,out,context):
    work=Path(out); work.mkdir(parents=True,exist_ok=False)
    train_dev=work/"train_dev.jsonl";panel=work/"panel.jsonl"
    count=collections.Counter();category=collections.defaultdict(collections.Counter)
    groups={};hashes=set();near=set();ids=set()
    panel_lens=[];panel_docs=[]
    with open(candidate,encoding="utf-8") as source,train_dev.open("w",encoding="utf-8") as td,panel.open("w",encoding="utf-8") as pf,(work/"panel.bin").open("wb") as pb:
        for line in source:
            d=json.loads(line);raw=d["text"].encode("utf-8")
            require(digest(raw)==d["sha256"] and d["sha256"] not in hashes and d["near_group"] not in near and d["doc_id"] not in ids,"candidate document identity collision")
            hashes.add(d["sha256"]);near.add(d["near_group"]);ids.add(d["doc_id"])
            sp=d["split"];g=d["split_group"]
            require(sp in ("train","dev"),"unexpected original split")
            if sp=="dev" and int(digest("sealed-language-v1:"+g)[:16],16)%2==0: sp="withheld"
            require(groups.setdefault(g,sp)==sp,"group leakage")
            n=max(0,len(raw)-1);count[sp+"_docs"]+=1;count[sp+"_raw_bytes"]+=len(raw)
            category[d["category"]][sp+"_docs"]+=1
            if sp=="withheld":
                pf.write(json.dumps(d,ensure_ascii=False)+"\n")
                for i in range(0,n,context):
                    length=min(context,n-i);pb.write(raw[i:i+length+1]+b"\0"*(context-length));panel_lens.append(length);panel_docs.append(count["withheld_docs"])
                count["withheld_targets"]+=n;category[d["category"]]["withheld_targets"]+=n
            else:
                td.write(line)
                count[sp+"_targets"]+=n if sp=="dev" else (n//context)*context
                category[d["category"]][sp+"_targets"]+=n if sp=="dev" else (n//context)*context
    require(all(count[s+"_docs"]>0 for s in ("train","dev","withheld")),"empty partition")
    np.save(work/"panel_lengths.npy",np.asarray(panel_lens,dtype=np.int64),allow_pickle=False)
    np.save(work/"panel_docs.npy",np.asarray(panel_docs,dtype=np.int64),allow_pickle=False)
    require(sum(panel_lens)==count["withheld_targets"],"withheld target mismatch")
    return {"counts":dict(count),"categories":{k:dict(v) for k,v in category.items()},"train_dev_sha256":sha(train_dev),"withheld_inventory_sha256":sha(panel),"panel_files":{n:sha(work/n) for n in ("panel.bin","panel_lengths.npy","panel_docs.npy")},"panel_rows":len(panel_lens),"context":context,"split_rule":"held-out candidate DEV groups split by sha256('sealed-language-v1:'+group) parity; no official TEST","panel_status":"PROPOSED_WITHHELD_NOT_INDEPENDENTLY_REVIEWED"}

def execute(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=False);audit=out/"audit";audit.mkdir()
    expected=read(args.expected);orig=read(args.original);plan=read(args.plan);candidate_recipe=read(args.candidate_recipe)
    require(candidate_recipe["status"]=="CANDIDATE_ONLY_NOT_ADMITTED","wrong recipe")
    result=acquire(args.original,args.plan,out/"replay",out/"private_attribution.jsonl" if getattr(args,"private_attribution",False) else None)
    src=out/"replay"/"candidate.jsonl"
    matching=result["candidate_sha256"]==expected["candidate_sha256"]
    public={"status":"REPLAY_MATCH" if matching else "REPLAY_MISMATCH","expected_candidate_sha256":expected["candidate_sha256"],"actual_candidate_sha256":result["candidate_sha256"],"replay":result,"scientific_training_updates":0,"raw_uploaded":False}
    write(audit/"replay.json",public)
    require(matching and result["status"]=="CANDIDATE_QUOTAS_REACHED_NOT_ADMITTED","byte replay differs; no packing")
    parts=partition(src,out/"partition",plan["context"])
    # A candidate marker is NOT a fabricated reviewer approval.
    licenses={}
    inventory=out/"partition"/"train_dev.jsonl"
    with inventory.open(encoding="utf-8") as f:
        for line in f:
            d=json.loads(line);licenses.setdefault((d["dataset"],d["revision"]),set()).add(d["license"])
    # Existing compiler accepts one exact declared license per dataset/revision.
    # Preserve each original per-file CodeParrot license in private inventory,
    # then use a deterministic combined license label for the candidate compiler
    # (no rights approval is implied); all files retain the raw text SHA.
    normalized=out/"candidate_inventory.jsonl"
    with inventory.open(encoding="utf-8") as fin,normalized.open("w",encoding="utf-8") as fout:
        for line in fin:
            d=json.loads(line);key=(d["dataset"],d["revision"])
            d["source_license_metadata"]=d["license"]
            d["license"]="|".join(sorted(licenses[key]))
            fout.write(json.dumps(d,ensure_ascii=False)+"\n")
    review={"status":"CANDIDATE_ONLY","fixture":False,"inventory_sha256":sha(normalized),"recipe_sha256":sha(args.candidate_recipe),"reviewer":"NOT_INDEPENDENTLY_REVIEWED","rights_evidence":"NOT_APPROVED; dataset-card and per-file metadata only","dedup_evidence":"Approximate acquisition checks, no exhaustive near-duplicate review","contamination_evidence":"Group-isolated candidate split; external benchmark contamination not established","sources":[{"dataset":k[0],"revision":k[1],"license":"|".join(sorted(v))} for k,v in sorted(licenses.items())]}
    write(out/"candidate_review.json",review)
    p=compile_pack(args.candidate_recipe,normalized,out/"candidate_review.json",out/"pack")
    verified=verify_pack(out/"pack",args.candidate_recipe)
    require(p==verified and p["data_admission"]=="CANDIDATE_ONLY","candidate pack validation failed")
    public.update(status="EXACT_REPLAY_AND_CANDIDATE_PACK_VERIFIED_NOT_ADMITTED",partition=parts,pack_manifest=p,pack_manifest_sha256=sha(out/"pack"/"manifest.json"),candidate_inventory_sha256=sha(normalized),rights_review="PENDING",private_custody="UNESTABLISHED",full_training_fits=0)
    write(audit/"replay.json",public)
    print(json.dumps({k:v for k,v in public.items() if k!="replay"},sort_keys=True),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("original","candidate-recipe","plan","expected","out"):p.add_argument("--"+x,required=True)
    p.add_argument("--private-attribution",action="store_true");execute(p.parse_args())
