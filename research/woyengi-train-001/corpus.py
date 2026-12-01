"""Compile a reviewed local JSONL document inventory into matched byte schedules.

This does not download data or independently certify rights/near-duplicate review.
Only train/dev are accepted. No protected TEST access.
"""
import argparse, hashlib, json, re, shutil, tempfile
from pathlib import Path
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(2**20),b""): h.update(b)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write(path,obj):
    Path(path).write_text(json.dumps(obj,sort_keys=True,indent=2)+"\n",encoding="utf-8")

def require(ok,msg):
    if not ok: raise ValueError(msg)

def quotas(total,weights):
    require(type(total) is int and total>=0 and all(type(v) is int and v>=0 for v in weights.values()),"invalid quotas")
    den=sum(weights.values())
    require(den>0,"empty mixture")
    q={k:total*v//den for k,v in weights.items()}
    order=sorted(weights,key=lambda k:(-(total*weights[k]%den),k))
    for k in order[:total-sum(q.values())]: q[k]+=1
    return q

def stage_plan(r,scale):
    cfg=r["recipe"][scale]; stages=r["corpus"]["stage_mixture"]
    weights={str(i):s["updates"] for i,s in enumerate(stages)}
    step_counts=quotas(cfg["updates"],weights)
    return [dict(name=s["name"],windows=step_counts[str(i)]*cfg["global_sequences_per_update"],mixture_pct=s["mixture_pct"]) for i,s in enumerate(stages)]

def schedules(pools,stages,seed):
    rng=np.random.default_rng(seed)
    p={k:rng.permutation(np.asarray(v,dtype=np.int64)) for k,v in pools.items()}
    off={k:0 for k in p}; parts=[]; receipts=[]
    for s in stages:
        q=quotas(s["windows"],s["mixture_pct"]); pieces=[]
        for k,n in q.items():
            require(k in p and off[k]+n<=len(p[k]),"insufficient unique windows: "+k)
            pieces.append(p[k][off[k]:off[k]+n]); off[k]+=n
        parts.append(rng.permutation(np.concatenate(pieces)))
        receipts.append({"stage":s["name"],"category_windows":q,"windows":s["windows"]})
    staged=np.concatenate(parts); shuffled=rng.permutation(staged)
    require(len(np.unique(staged))==len(staged),"duplicate exposure")
    require(np.array_equal(np.sort(staged),np.sort(shuffled)),"unmatched controls")
    return staged,shuffled,receipts

def compile_pack(recipe_path,inventory,review_path,out,scale="calibration"):
    recipe_path,inventory,review_path,out=map(Path,(recipe_path,inventory,review_path,out))
    r=read(recipe_path); review=read(review_path)
    require(scale in ("calibration","primary"),"unknown scale")
    cfg=r["recipe"][scale]; t=cfg["context"]; b=cfg["global_sequences_per_update"]; steps=cfg["updates"]
    require(t>0 and b>0 and steps>0 and t*b*steps==cfg["target_bytes"],"bad exposure")
    require(review.get("inventory_sha256")==sha(inventory) and review.get("recipe_sha256")==sha(recipe_path),"review/input hash mismatch")
    fixture=review.get("fixture") is True
    status=review.get("status")
    require((fixture and status=="FIXTURE_ONLY") or (not fixture and status in ("APPROVED","CANDIDATE_ONLY")),"invalid data review status")
    require(all(isinstance(review.get(k),str) and review[k].strip() for k in ("rights_evidence","dedup_evidence","contamination_evidence","reviewer")),"review evidence missing")
    sources={(s["dataset"],s["revision"]):s["license"] for s in review["sources"]}
    require(len(sources)==len(review["sources"]) and bool(sources),"invalid source lock")
    allowed=r["corpus"]["sources"]
    for (ds,rev),license_id in sources.items():
        require(re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}",rev) and license_id.strip(),"unpinned source")
        require(ds in {x for values in allowed.values() for x in values},"unknown dataset")
    require(not out.exists(),"refuse overwrite")
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=".packing-",dir=out.parent))
    try:
        pools={k:[] for k in allowed}; rows={"train":0,"dev":0}; dropped={"train":0,"dev":0}
        ids=set(); hashes=set(); near=set(); groups={}; dev_lengths=[]; dev_docs=[]; counts={}
        categories=sorted(allowed); category_id={k:i for i,k in enumerate(categories)}
        train_categories=[]
        with open(inventory,encoding="utf-8") as fin, open(tmp/"train.bin","wb") as tr, open(tmp/"dev.bin","wb") as dv, open(tmp/"document_index.jsonl","w",encoding="utf-8") as idx:
            for line_no,line in enumerate(fin,1):
                d=json.loads(line); sp=d["split"]; cat=d["category"]; ds=d["dataset"]; rev=d["revision"]
                require(sp in ("train","dev"),"non-admitted split")
                require(cat in allowed and ds in allowed[cat] and sources.get((ds,rev))==d["license"] and (ds,rev) in sources,"source/category mismatch")
                raw=d["text"].encode("utf-8"); h=hashlib.sha256(raw).hexdigest()
                require(h==d["sha256"],"document hash mismatch")
                doc,ng,sg=d["doc_id"],d["near_group"],d["split_group"]
                require(all(isinstance(x,str) and x.strip() for x in (doc,ng,sg)),"missing group")
                require(doc not in ids and h not in hashes and ng not in near,"duplicate document/group")
                require(groups.setdefault(sg,sp)==sp,"cross-split group leakage")
                ids.add(doc); hashes.add(h); near.add(ng)
                n=max(0,len(raw)-1); counts[sp]=counts.get(sp,0)+1
                first=rows[sp]; first_dropped=dropped[sp]
                for i in range(0,n,t):
                    length=min(t,n-i)
                    if sp=="train" and length<t:
                        dropped[sp]+=length; continue
                    w=raw[i:i+length+1]
                    if sp=="train":
                        pools[cat].append(rows[sp]);train_categories.append(category_id[cat]);tr.write(w)
                    else:
                        dv.write(w+b"\0"*(t-length))
                        dev_lengths.append(length); dev_docs.append(line_no)
                    rows[sp]+=1
                idx.write(json.dumps({"line":line_no,"doc_id":doc,"sha256":h,"dataset":ds,"revision":rev,"license":d["license"],"category":cat,"split":sp,"near_group":ng,"split_group":sg,"first_row":first,"rows":rows[sp]-first,"target_bytes":n,"dropped_targets":dropped[sp]-first_dropped},sort_keys=True)+"\n")
        require(rows["train"]>0 and rows["dev"]>0,"empty train/dev")
        np.save(tmp/"dev_lengths.npy",np.asarray(dev_lengths,dtype=np.int64),allow_pickle=False)
        np.save(tmp/"dev_docs.npy",np.asarray(dev_docs,dtype=np.int64),allow_pickle=False)
        np.save(tmp/"train_categories.npy",np.asarray(train_categories,dtype=np.int16),allow_pickle=False)
        plan=stage_plan(r,scale)
        stage_receipts={}
        seeds=sorted({v["seed"] for v in r["runs"]})
        require(bool(seeds),"no registered seeds")
        for seed in seeds:
            a,z,receipt=schedules(pools,plan,seed)
            require(len(a)==steps*b,"budget mismatch")
            np.save(tmp/f"staged_ce-{seed}.npy",a,allow_pickle=False)
            np.save(tmp/f"shuffled_same_multiset_ce-{seed}.npy",z,allow_pickle=False)
            stage_receipts[str(seed)]=receipt
        manifest={"fixture":fixture,"data_admission":status,"scale":scale,"context":t,"batch":b,"steps":steps,"target_bytes":t*b*steps,
            "recipe_sha256":sha(recipe_path),"inventory_sha256":sha(inventory),"review_sha256":sha(review_path),
            "rows":rows,"document_counts":counts,"dropped_target_bytes":dropped,"dev_targets":sum(dev_lengths),
            "categories":categories,"eligible_category_windows":{k:len(v) for k,v in pools.items()},"stage_receipts":stage_receipts,
            "files":{p.name:sha(p) for p in sorted(tmp.iterdir())}}
        write(tmp/"manifest.json",manifest); tmp.rename(out); return manifest
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True); raise

def verify_pack(root,recipe_path):
    root=Path(root); m=read(root/"manifest.json"); r=read(recipe_path)
    require(m.get("data_admission") in ("FIXTURE_ONLY","CANDIDATE_ONLY","APPROVED") and m.get("fixture")==(m["data_admission"]=="FIXTURE_ONLY"),"data admission marker mismatch")
    require(m["recipe_sha256"]==sha(recipe_path),"recipe hash mismatch")
    cfg=r["recipe"][m["scale"]]
    require((m["context"],m["batch"],m["steps"],m["target_bytes"])==(cfg["context"],cfg["global_sequences_per_update"],cfg["updates"],cfg["target_bytes"]),"pack budget mismatch")
    seeds=sorted({x["seed"] for x in r["runs"]})
    expected={"train.bin","dev.bin","dev_lengths.npy","dev_docs.npy","train_categories.npy","document_index.jsonl"}|{f"{v}-{s}.npy" for v in ("staged_ce","shuffled_same_multiset_ce") for s in seeds}
    require(set(m["files"])==expected,"unexpected pack files")
    for name,h in m["files"].items(): require(sha(root/name)==h,"corrupt pack: "+name)
    for sp,n in m["rows"].items(): require((root/(sp+".bin")).stat().st_size==n*(m["context"]+1),"invalid row size")
    categories=sorted(r["corpus"]["sources"])
    require(m["categories"]==categories,"category metadata mismatch")
    cat=np.load(root/"train_categories.npy",allow_pickle=False)
    require(cat.dtype==np.int16 and cat.shape==(m["rows"]["train"],) and cat.min()>=0 and cat.max()<len(categories),"invalid category IDs")
    require({k:int((cat==i).sum()) for i,k in enumerate(categories)}==m["eligible_category_windows"],"category population mismatch")
    plan=stage_plan(r,m["scale"])
    for seed in seeds:
        a=np.load(root/f"staged_ce-{seed}.npy",allow_pickle=False); z=np.load(root/f"shuffled_same_multiset_ce-{seed}.npy",allow_pickle=False)
        require(a.dtype==z.dtype==np.int64 and a.shape==z.shape==(m["batch"]*m["steps"],),"invalid schedule shape")
        require(a.min()>=0 and a.max()<m["rows"]["train"] and len(np.unique(a))==len(a) and np.array_equal(np.sort(a),np.sort(z)),"invalid paired order")
        offset=0; actual=[]
        for stage in plan:
            window=a[offset:offset+stage["windows"]];offset+=stage["windows"]
            observed={k:int((cat[window]==i).sum()) for i,k in enumerate(categories)}
            expected=quotas(stage["windows"],stage["mixture_pct"])
            require(observed==expected,"stage category quota mismatch")
            actual.append({"stage":stage["name"],"category_windows":observed,"windows":stage["windows"]})
        require(offset==len(a) and actual==m["stage_receipts"][str(seed)],"stage receipt mismatch")
    lens=np.load(root/"dev_lengths.npy",allow_pickle=False); docs=np.load(root/"dev_docs.npy",allow_pickle=False)
    require(lens.shape==docs.shape==(m["rows"]["dev"],) and (lens>0).all() and (lens<=m["context"]).all() and int(lens.sum())==m["dev_targets"],"invalid dev mask")
    offsets={"train":0,"dev":0};dropped={"train":0,"dev":0}; counts={}; ids=set(); hashes=set(); near=set(); groups={}; t=m["context"]
    with open(root/"document_index.jsonl",encoding="utf-8") as idx:
        for line_no,line in enumerate(idx,1):
            d=json.loads(line);sp=d["split"];n=d["target_bytes"];nr=d["rows"];first=d["first_row"];k=d["category"]
            require(sp in offsets and d["line"]==line_no and k in categories and first==offsets[sp] and nr>=0 and n>=0,"document index invalid")
            require(d["doc_id"] not in ids and d["sha256"] not in hashes and d["near_group"] not in near and groups.setdefault(d["split_group"],sp)==sp,"document index overlap")
            ids.add(d["doc_id"]);hashes.add(d["sha256"]);near.add(d["near_group"])
            if sp=="train":
                require(nr==n//t and d["dropped_targets"]==n%t and (cat[first:first+nr]==categories.index(k)).all(),"document train mapping invalid")
            else:
                require(nr==(n+t-1)//t and d["dropped_targets"]==0 and int(lens[first:first+nr].sum())==n and (docs[first:first+nr]==line_no).all(),"document dev mapping invalid")
            offsets[sp]+=nr; dropped[sp]+=d["dropped_targets"];counts[sp]=counts.get(sp,0)+1
    require(offsets==m["rows"] and dropped==m["dropped_target_bytes"] and counts==m["document_counts"],"document totals invalid")
    return m

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--recipe",required=True);p.add_argument("--inventory",required=True);p.add_argument("--review",required=True);p.add_argument("--out",required=True);p.add_argument("--scale",choices=["calibration","primary"],default="calibration")
    a=p.parse_args(); print(json.dumps(compile_pack(a.recipe,a.inventory,a.review,a.out,a.scale),indent=2))
