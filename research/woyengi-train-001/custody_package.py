"""Package exact candidate data for private review. Never upload plaintext on public CI.
A public recipient key is permitted; private key is not present on runner.
"""
import argparse,collections,json,zipfile,subprocess,tempfile,os
from pathlib import Path
from corpus import read,write,sha,require

def package(work,expected_path,public_key,out):
    work,out=Path(work),Path(out);out.mkdir(parents=True,exist_ok=False)
    expected=read(expected_path);actual=read(work/"audit/replay.json")
    require(actual["status"]=="EXACT_REPLAY_AND_CANDIDATE_PACK_VERIFIED_NOT_ADMITTED" and actual["actual_candidate_sha256"]==expected["actual_candidate_sha256"],"candidate replay not exact")
    require(actual["pack_manifest_sha256"]==expected["pack_manifest_sha256"] and actual["partition"]==expected["partition"],"pack/panel drift")
    candidate=work/"replay/candidate.jsonl";attrib=work/"private_attribution.jsonl"
    require(sha(candidate)==expected["actual_candidate_sha256"],"raw candidate hash mismatch")
    stats=collections.Counter();source_stats=collections.defaultdict(collections.Counter)
    import itertools
    with candidate.open(encoding="utf-8") as a,attrib.open(encoding="utf-8") as b:
        for l,r in itertools.zip_longest(a,b):
            require(l is not None and r is not None,"attribution row mismatch")
            d=json.loads(l);v=json.loads(r);require(d["doc_id"]==v["doc_id"] and d["sha256"]==v["sha256"] and d["revision"]==v["revision"],"attribution identity mismatch")
            stats["documents"]+=1
            loc=v["source_locator"];s=source_stats[d["dataset"]];s["documents"]+=1
            for key in ("url","repo_name","path","file_path","id","commit_id"):
                if loc.get(key):s["with_"+key]+=1
    require(stats["documents"]==sum(expected["partition"]["counts"][k+"_docs"] for k in ("train","dev","withheld")),"attribution count mismatch")
    files={"candidate.jsonl":candidate,"private_attribution.jsonl":attrib,"replay.json":work/"audit/replay.json","pack_manifest.json":work/"pack/manifest.json","candidate_review.json":work/"candidate_review.json"}
    # Raw candidate reconstructs train/dev and withheld data; never include private
    # key, environment variables, credentials, or arbitrary workspace paths.
    with tempfile.TemporaryDirectory() as td:
        temp=Path(td);archive=temp/"WOYENGI_TRAIN_001_RAW_CANDIDATE.zip"
        meta={"status":"PRIVATE_REVIEW_CANDIDATE_NOT_ADMITTED","files":{k:{"sha256":sha(v),"size":v.stat().st_size} for k,v in files.items()},"candidate_sha256":sha(candidate),"attribution_counts":{k:dict(v) for k,v in source_stats.items()},"training_admitted":False,"rights_review":"PENDING"}
        with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
            for k,v in files.items():z.write(v,k)
            z.writestr("CUSTODY_MANIFEST.json",json.dumps(meta,sort_keys=True,indent=2)+"\n")
        with zipfile.ZipFile(archive) as z:require(z.testzip() is None,"archive CRC failed")
        gh=temp/"gnupg";gh.mkdir(mode=0o700)
        subprocess.run(["gpg","--homedir",str(gh),"--batch","--import",str(public_key)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        keys=subprocess.check_output(["gpg","--homedir",str(gh),"--batch","--with-colons","--list-keys"],text=True)
        fprs=[line.split(":")[9] for line in keys.splitlines() if line.startswith("fpr:")]
        fingerprint="99965DD7DD9486E07FFF80D3175F82280324C934"
        require(fprs==[fingerprint],"unexpected recipient key")
        encrypted=temp/"candidate.zip.gpg"
        subprocess.run(["gpg","--homedir",str(gh),"--batch","--yes","--trust-model","always","--recipient",fingerprint,"--cipher-algo","AES256","--compress-algo","none","--encrypt","--output",str(encrypted),str(archive)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        # Split ciphertext only into bounded pieces. No plaintext uploaded.
        pieces=[]
        with encrypted.open("rb") as stream:
            for i in range(1000):
                data=stream.read(24*1024*1024)
                if not data:break
                path=out/f"cipher-{i:03d}.gpgpart";path.write_bytes(data);pieces.append({"name":path.name,"size_bytes":len(data),"sha256":sha(path)})
            else:raise ValueError("too many archive pieces")
        receipt={"status":"ENCRYPTED_TRANSPORT_READY_NOT_PRIVATE_RESTORE","recipient_fingerprint":fingerprint,"archive_sha256":sha(archive),"archive_size":archive.stat().st_size,"ciphertext_sha256":sha(encrypted),"ciphertext_size":encrypted.stat().st_size,"pieces":pieces,"candidate_sha256":sha(candidate),"attribution_counts":meta["attribution_counts"],"raw_public_upload":False,"training_admitted":False}
        write(out/"transfer.json",receipt);print(json.dumps(receipt,sort_keys=True),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("work","expected","public-key","out"):p.add_argument("--"+x,required=True)
    a=p.parse_args();package(a.work,a.expected,a.public_key,a.out)
