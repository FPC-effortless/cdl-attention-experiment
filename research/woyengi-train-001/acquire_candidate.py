"""Real-data candidate acquisition. Does not create training admission or upload text."""
import argparse,collections,hashlib,json,math,os,re,time,unicodedata
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
from corpus import read,write,sha,quotas,stage_plan,require

def digest(x):
    return hashlib.sha256(x.encode("utf-8") if isinstance(x,str) else x).hexdigest()

def group_key(row,source,rawhash):
    if "code_license_allowlist" in source:
        repo=row.get("repo_name")
        if not isinstance(repo,str) or not repo.strip(): return None
        return digest("code-repo:"+repo.strip().casefold())
    url=row.get("url")
    if isinstance(url,str) and url:
        p=urlsplit(url)
        if p.netloc:
            return digest("url:"+p.netloc.casefold()+p.path.rstrip("/"))
    return digest("content:"+rawhash)

def simhash64(normal):
    # Deterministic approximation: sampled five-word shingles, not exhaustive MinHash.
    words=normal.split()
    n=max(1,len(words)-4)
    positions=range(n) if n<=512 else (i*(n-1)//511 for i in range(512))
    hs={int.from_bytes(hashlib.blake2b(" ".join(words[i:i+5]).encode(),digest_size=8).digest(),"little") for i in positions}
    a=np.asarray(sorted(hs),dtype="<u8").view(np.uint8)
    bits=np.unpackbits(a,bitorder="little").reshape(-1,64).sum(axis=0)
    return sum(int(v)* (1<<i) for i,v in enumerate(bits*2>=len(hs)))

class Dedup:
    def __init__(self):
        self.raw=set();self.normal=set();self.bands=collections.defaultdict(list)
    def offer(self,raw):
        h=digest(raw)
        if h in self.raw:return None,"raw_duplicate"
        norm=" ".join(unicodedata.normalize("NFKC",raw.decode("utf-8")).casefold().split())
        nh=digest(norm)
        if nh in self.normal:return None,"normalized_duplicate"
        sig=simhash64(norm);keys=[(i,(sig>>(i*16))&65535) for i in range(4)]
        candidates=set(v for k in keys for v in self.bands[k])
        if any((sig^v).bit_count()<=3 for v in candidates):return None,"simhash_duplicate"
        self.raw.add(h);self.normal.add(nh)
        for k in keys:self.bands[k].append(sig)
        return digest("near:"+nh),None

def target_counts(recipe,plan):
    need=collections.Counter()
    for stage in stage_plan(recipe,"calibration"):need.update(quotas(stage["windows"],stage["mixture_pct"]))
    by_key={}
    for k,n in need.items():
        selected={s["key"]:s["share"] for s in plan["sources"] if s["category"]==k}
        require(sum(selected.values())==100,"invalid source share")
        by_key.update(quotas(math.ceil(n*plan["margin"]),selected))
    return dict(need),by_key

def resolve(source,api):
    info=api.dataset_info(source["repo"],revision=source["revision"],token=False)
    rev=info.sha
    require(isinstance(rev,str) and re.fullmatch("[0-9a-f]{40}",rev),"unresolved immutable revision")
    require(source["revision"]=="main" or rev.startswith(source["revision"]),"unexpected dataset revision")
    require(info.gated in (False,None) and not info.private,"gated/private dataset")
    return rev

def acquire(recipe_path,plan_path,out,attribution_path=None):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    recipe=read(recipe_path);plan=read(plan_path);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    audit=out/"audit";audit.mkdir()
    require(plan["context"]==recipe["recipe"]["calibration"]["context"],"context mismatch")
    need,targets=target_counts(recipe,plan);t=plan["context"]
    stats={};totals=collections.Counter();dedup=Dedup();api=HfApi()
    private=out/"candidate.jsonl";start=time.monotonic()
    def report(status):
        summary={"status":status,"recipe_sha256":sha(recipe_path),"plan_sha256":sha(plan_path),
            "required_train_windows":need,"target_train_windows_by_source":targets,"observed_train_windows":dict(totals),
            "covered":{k:totals[k]>=v for k,v in need.items()},"sources":stats,"elapsed_seconds":time.monotonic()-start,
            "candidate_sha256":sha(private) if private.exists() else None,"training_admitted":False,
            "protected_test_accessed":False,"raw_corpus_uploaded":False}
        write(audit/"acquisition.json",summary)
    from contextlib import nullcontext
    attribution_context=Path(attribution_path).open("w",encoding="utf-8") if attribution_path is not None else nullcontext(None)
    with private.open("w",encoding="utf-8") as f,(audit/"document_hashes.jsonl").open("w",encoding="utf-8") as receipt,attribution_context as attrib:
        for source in plan["sources"]:
            key=source["key"];s={"dataset":source["repo"],"config":source["config"],"requested_revision":source["revision"],"target_windows":targets[key],"status":"STARTED","counts":collections.Counter()}
            stats[key]=s;begin=time.monotonic()
            try:
                rev=resolve(source,api);s["revision"]=rev
                ds=load_dataset(source["repo"],name=source["config"],revision=rev,split="train",streaming=True,token=False,trust_remote_code=False)
                stream=ds.shuffle(seed=plan["seed"],buffer_size=plan["shuffle_buffer"])
                for i,row in enumerate(stream):
                    if i>=plan["max_rows_per_source"]:break
                    c=s["counts"];c["read_rows"]+=1
                    val=row.get(source["field"])
                    if not isinstance(val,str):c["missing_text"]+=1;continue
                    raw=val.encode("utf-8")
                    if len(raw)<t+1 or len(raw)>plan["max_doc_bytes"]:c["length_reject"]+=1;continue
                    lic=source["license"]
                    if "code_license_allowlist" in source:
                        lic=str(row.get("license","")).strip().casefold()
                        if lic not in source["code_license_allowlist"]:c["license_metadata_reject"]+=1;continue
                    h=digest(raw);group=group_key(row,source,h)
                    if group is None:c["missing_group"]+=1;continue
                    near,reason=dedup.offer(raw)
                    if reason:c[reason]+=1;continue
                    split="dev" if int(group[:16],16)%10000<int(plan["dev_fraction"]*10000) else "train"
                    n=(len(raw)-1)//t if split=="train" else (len(raw)-1+t-1)//t
                    doc=digest(source["repo"]+":"+str(source["config"])+":"+rev+":"+str(i)+":"+h)
                    rec={"doc_id":doc,"dataset":source["repo"],"revision":rev,"license":lic,
                        "category":source["category"],"split":split,"split_group":group,"near_group":near,"sha256":h}
                    f.write(json.dumps(dict(rec,text=val),ensure_ascii=False)+"\n")
                    if attrib is not None:
                        loc={k:row[k] for k in ("id","url","repo_name","path","file_path","license","dump","date","language","file_id","commit_id","revision") if k in row and isinstance(row[k],(str,int,float,bool))}
                        attrib.write(json.dumps({"doc_id":doc,"sha256":h,"dataset":source["repo"],"config":source["config"],"revision":rev,"stream_index":i,"source_locator":loc},ensure_ascii=False,sort_keys=True)+"\n")
                    receipt.write(json.dumps(dict(rec,source_key=key,stream_index=i,raw_bytes=len(raw),windows=n),sort_keys=True)+"\n")
                    c[split+"_docs"]+=1;c[split+"_windows"]+=n;c[split+"_raw_bytes"]+=len(raw)
                    if split=="train":totals[source["category"]]+=n
                    if c["train_windows"]>=targets[key]:break
                s["status"]="QUOTA_REACHED" if s["counts"]["train_windows"]>=targets[key] else "QUOTA_SHORTFALL"
            except Exception as exc:
                # Do not print row contents or signed URLs from exceptions.
                s["status"]="SOURCE_ERROR";s["error_type"]=type(exc).__name__
            s["seconds"]=time.monotonic()-begin
            f.flush();receipt.flush()
            print(json.dumps({"source":key,**s},sort_keys=True),flush=True)
            report("IN_PROGRESS")
    status="CANDIDATE_QUOTAS_REACHED_NOT_ADMITTED" if all(totals[k]>=v for k,v in need.items()) and all(s["status"]=="QUOTA_REACHED" for s in stats.values()) else "CANDIDATE_INCOMPLETE"
    report(status)
    return read(audit/"acquisition.json")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--recipe",required=True);p.add_argument("--plan",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    print(json.dumps(acquire(a.recipe,a.plan,a.out),sort_keys=True),flush=True)
