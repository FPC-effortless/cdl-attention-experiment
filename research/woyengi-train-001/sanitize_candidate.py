"""Actual-data hygiene and candidate packing. Never logs raw detected values."""
import argparse,collections,itertools,json,re,shutil,tempfile,zipfile,subprocess
from pathlib import Path
from acquire_candidate import Dedup,digest
from replay_candidate import partition
from corpus import read,write,sha,require,compile_pack,verify_pack

EMAIL=re.compile(r'\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b')
RISK=re.compile(r'-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----|\b(?:gh[pousr]_[A-Za-z0-9]{30,255}|github_pat_[A-Za-z0-9_]{50,255}|(?:AKIA|ASIA)[A-Z0-9]{16})\b|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b')
FPR="99965DD7DD9486E07FFF80D3175F82280324C934"

def clean_text(text):
    return EMAIL.subn("[EMAIL_REDACTED]",text)
def clean_locator(text):
    return EMAIL.sub("[EMAIL_REDACTED]",RISK.sub("[SECRET_REDACTED]",text))

def execute(a):
    work=Path(a.work);out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    expected=read(a.expected);actual=read(work/"audit/replay.json");candidate=work/"replay/candidate.jsonl";attrib=work/"private_attribution.jsonl"
    require(actual["pack_manifest_sha256"]==expected["pack_manifest_sha256"] and sha(candidate)==expected["actual_candidate_sha256"],"parent candidate drift")
    raw=out/"candidate.jsonl";loc=out/"private_attribution.jsonl"
    quarantine=set()
    with candidate.open(encoding="utf-8") as f:
        for line in f:
            d=json.loads(line)
            if RISK.search(d["text"]):quarantine.add(d["split_group"])
    counts=collections.Counter();eligible=collections.Counter();by=collections.defaultdict(collections.Counter);dedup=Dedup();groups={}
    with candidate.open(encoding="utf-8") as f,attrib.open(encoding="utf-8") as g,raw.open("w",encoding="utf-8") as dst,loc.open("w",encoding="utf-8") as ds:
        for l,r in itertools.zip_longest(f,g):
            require(l is not None and r is not None,"attribution length mismatch")
            d=json.loads(l);v=json.loads(r);old=d["text"];h=digest(old);cat=d["category"];c=by[cat]
            require(h==d["sha256"]==v["sha256"] and d["doc_id"]==v["doc_id"],"source identity mismatch")
            counts["input_documents"]+=1
            if d["split_group"] in quarantine:counts["quarantined_documents"]+=1;c["quarantined_documents"]+=1;continue
            text,n=clean_text(old);data=text.encode("utf-8")
            if n:counts["email_redacted_documents"]+=1;counts["email_redactions"]+=n;c["email_redacted_documents"]+=1
            require(not RISK.search(text) and not EMAIL.search(text),"residual detected pattern")
            if len(data)<1025:counts["length_reject"]+=1;c["length_reject"]+=1;continue
            near,reason=dedup.offer(data)
            if reason:counts[reason]+=1;c[reason]+=1;continue
            require(groups.setdefault(d["split_group"],d["split"])==d["split"],"cross-split group")
            d.update(source_sha256=h,sha256=digest(data),near_group=near,text=text)
            v.update(source_sha256=h,sha256=d["sha256"],source_locator_sha256=digest(json.dumps(v["source_locator"],sort_keys=True,ensure_ascii=False)))
            v["source_locator"]={k:clean_locator(x) if isinstance(x,str) else x for k,x in v["source_locator"].items()}
            dst.write(json.dumps(d,ensure_ascii=False)+"\n");ds.write(json.dumps(v,ensure_ascii=False,sort_keys=True)+"\n")
            counts["output_documents"]+=1;c[d["split"]+"_docs"]+=1;c[d["split"]+"_raw_bytes"]+=len(data)
            if d["split"]=="train":eligible[cat]+=(len(data)-1)//1024
    required=collections.Counter()
    from corpus import stage_plan,quotas
    for s in stage_plan(read(a.recipe),"calibration"):required.update(quotas(s["windows"],s["mixture_pct"]))
    audit={"status":"SANITIZED_CANDIDATE_NOT_ADMITTED","parent_candidate_sha256":expected["actual_candidate_sha256"],"candidate_sha256":sha(raw),"attribution_sha256":sha(loc),"counts":dict(counts),"quarantined_split_groups":len(quarantine),"categories":{k:dict(v) for k,v in by.items()},"eligible_train_windows":dict(eligible),"required_train_windows":dict(required),"coverage":{k:eligible[k]>=n for k,n in required.items()},"training_admitted":False,"protected_test_accessed":False,"limits":"Pattern scan does not establish absence of all PII or secrets. Rededuplicated exact/normalized and approximate SimHash. External rights, privacy, benchmark review remain outstanding."}
    public=Path(a.public);public.mkdir(parents=True,exist_ok=False);write(public/"sanitization.json",audit);print(json.dumps(audit,sort_keys=True),flush=True)
    require(all(audit["coverage"].values()),"sanitized corpus quota shortfall")
    parts=partition(raw,out/"partition",1024)
    inventory=out/"partition/train_dev.jsonl";licenses={}
    with inventory.open(encoding="utf-8") as f:
        for line in f:
            d=json.loads(line);licenses.setdefault((d["dataset"],d["revision"]),set()).add(d["license"])
    normalized=out/"candidate_inventory.jsonl"
    with inventory.open(encoding="utf-8") as f,normalized.open("w",encoding="utf-8") as g:
        for line in f:
            d=json.loads(line);d["source_license_metadata"]=d["license"];d["license"]="|".join(sorted(licenses[(d["dataset"],d["revision"])]))
            g.write(json.dumps(d,ensure_ascii=False)+"\n")
    review={"status":"CANDIDATE_ONLY","fixture":False,"inventory_sha256":sha(normalized),"recipe_sha256":sha(a.recipe),"reviewer":"NOT_INDEPENDENTLY_REVIEWED","rights_evidence":"NOT_APPROVED; dataset-card and per-file metadata only","dedup_evidence":"Post-transform raw/normalized/approximate SimHash; external review pending","contamination_evidence":"Group-isolated candidate only","sources":[{"dataset":k[0],"revision":k[1],"license":"|".join(sorted(v))} for k,v in sorted(licenses.items())]}
    write(out/"candidate_review.json",review)
    m=compile_pack(a.recipe,normalized,out/"candidate_review.json",out/"pack");require(m==verify_pack(out/"pack",a.recipe) and m["data_admission"]=="CANDIDATE_ONLY","pack verification failed")
    audit.update(status="SANITIZED_CANDIDATE_PACK_VERIFIED_NOT_ADMITTED",partition=parts,pack_manifest=m,pack_manifest_sha256=sha(out/"pack/manifest.json"),candidate_inventory_sha256=sha(normalized),actual_candidate_sha256=sha(raw))
    write(public/"sanitization.json",audit);print(json.dumps(audit,sort_keys=True),flush=True)
    files={"candidate.jsonl":raw,"private_attribution.jsonl":loc,"sanitization.json":public/"sanitization.json","pack_manifest.json":out/"pack/manifest.json","candidate_review.json":out/"candidate_review.json"}
    with tempfile.TemporaryDirectory() as td:
        t=Path(td);plain=t/"candidate.zip";meta={"status":"SANITIZED_PRIVATE_REVIEW_CANDIDATE_NOT_ADMITTED","candidate_sha256":sha(raw),"files":{k:{"sha256":sha(v),"size":v.stat().st_size} for k,v in files.items()}}
        with zipfile.ZipFile(plain,"w",zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
            for k,v in files.items():z.write(v,k)
            z.writestr("CUSTODY_MANIFEST.json",json.dumps(meta,sort_keys=True,indent=2)+"\n")
        with zipfile.ZipFile(plain) as z:require(z.testzip() is None,"archive CRC")
        home=t/"gnupg";home.mkdir(mode=0o700);subprocess.run(["gpg","--homedir",str(home),"--batch","--import",a.public_key],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        keys=subprocess.check_output(["gpg","--homedir",str(home),"--batch","--with-colons","--list-keys"],text=True)
        require([x.split(":")[9] for x in keys.splitlines() if x.startswith("fpr:")]==[FPR],"unexpected recipient")
        encrypted=t/"candidate.gpg";subprocess.run(["gpg","--homedir",str(home),"--batch","--yes","--trust-model","always","--recipient",FPR,"--cipher-algo","AES256","--compress-algo","none","--encrypt","--output",str(encrypted),str(plain)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        pieces=[]
        with encrypted.open("rb") as f:
            for i in range(1000):
                b=f.read(24*1024*1024)
                if not b:break
                q=public/f"cipher-{i:03d}.gpgpart";q.write_bytes(b);pieces.append({"name":q.name,"size_bytes":len(b),"sha256":sha(q)})
            else:raise ValueError("too many pieces")
        receipt={"status":"SANITIZED_ENCRYPTED_TRANSPORT_READY","archive_sha256":sha(plain),"archive_size":plain.stat().st_size,"ciphertext_sha256":sha(encrypted),"ciphertext_size":encrypted.stat().st_size,"candidate_sha256":sha(raw),"recipient_fingerprint":FPR,"pieces":pieces,"raw_public_upload":False,"training_admitted":False}
        write(public/"transfer.json",receipt);print(json.dumps(receipt,sort_keys=True),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("work","expected","recipe","out","public","public-key"):p.add_argument("--"+k,required=True)
    execute(p.parse_args())
