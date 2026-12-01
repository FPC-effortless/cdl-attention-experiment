"""Prepare a private Kaggle GPU engineering calibration kernel; never submit automatically."""
import argparse, hashlib, json, pathlib, re
p=argparse.ArgumentParser()
p.add_argument("--owner",required=True)
p.add_argument("--dataset",required=True,help="Authorized private dataset owner/slug")
p.add_argument("--data-root",required=True,help="Absolute mounted MUSDB-HQ root under /kaggle/input")
p.add_argument("--dataset-digest",required=True,help="SHA256 of the canonical dataset file manifest")
p.add_argument("--commit",required=True)
p.add_argument("--arm",choices=["band-HH","band-U","band-GRU","band-GQA"],required=True)
p.add_argument("--out",type=pathlib.Path,required=True)
a=p.parse_args()
assert re.fullmatch(r"[a-zA-Z0-9_-]+",a.owner)
assert re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+",a.dataset)
assert re.fullmatch(r"[0-9a-f]{64}",a.dataset_digest)
assert re.fullmatch(r"[0-9a-f]{40}",a.commit)
assert pathlib.PurePosixPath(a.data_root).is_relative_to("/kaggle/input") and ".." not in pathlib.PurePosixPath(a.data_root).parts
root=pathlib.Path(__file__).parent
index=json.loads((root/"archive-index.json").read_text())
sources={}
for name,expected in index["recorded_source_sha256"].items():
    data=(root/"recorded"/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==expected, name
    sources[name]=data.decode("utf-8")
slug="cog-audio-005-cal-"+a.arm.lower()+"-"+a.commit[:8]
receipt={"source_commit":a.commit,"dataset":a.dataset,"dataset_digest":a.dataset_digest,"data_root":a.data_root,"arm":a.arm,"seed":11,"steps":20,"params":1000000,"batch":4,"seconds":4,"purpose":"engineering calibration only; no scientific endpoint"}
header="import pathlib, json, subprocess, sys, hashlib, time, torch\n"
header+="sources="+repr(sources)+"\nreceipt="+repr(receipt)+"\n"
worker=r'''
assert torch.cuda.is_available(), "GPU REQUIRED; no CPU fallback"
root=pathlib.Path(receipt["data_root"])
work=pathlib.Path("/kaggle/working")
src=work/"source";src.mkdir(exist_ok=True)
for name,content in sources.items():
    (src/name).write_bytes(content.encode("utf-8"))
(work/"submission.json").write_text(json.dumps(receipt,indent=2))
# Verify train/development source content before fitting; never inspect protected test.
subprocess.run([sys.executable,str(src/"make_musdb_manifest.py"),"--root",str(root),"--out",str(work/"split.json")],check=True)
split=json.loads((work/"split.json").read_text())
rows=[]
for rel in sorted(split["train"]+split["dev"]):
    for stem in ("bass","drums","other","vocals"):
        name=rel+"/"+stem+".wav";f=root/name
        assert f.resolve().is_relative_to((root/"train").resolve())
        with f.open("rb") as s:
            rows.append({"path":name,"bytes":f.stat().st_size,"sha256":hashlib.file_digest(s,"sha256").hexdigest()})
encoded=json.dumps(rows,sort_keys=True,separators=(",",":")).encode()
assert hashlib.sha256(encoded).hexdigest()==receipt["dataset_digest"], "DATASET CONTENT MISMATCH"
(work/"data-manifest.json").write_bytes(encoded)
gpu={"torch":torch.__version__,"cuda":torch.version.cuda,"devices":[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
(work/"environment.json").write_text(json.dumps(gpu,indent=2))
cmd=[sys.executable,str(src/"recorded_train.py"),"--root",str(root),"--manifest",str(work/"split.json"),"--arm",receipt["arm"],"--seed","11","--params","1000000","--steps","20","--batch","4","--seconds","4","--device","cuda","--eval-every","20","--out",str(work/"results")]
start=time.perf_counter()
with (work/"train.log").open("w") as log:
    result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
(work/"exit.json").write_text(json.dumps({"returncode":result.returncode,"seconds":time.perf_counter()-start,"purpose":"calibration only"},indent=2))
files=[]
for f in sorted(work.rglob("*")):
    if f.is_file() and f.name!="evidence.json":
        with f.open("rb") as stream: files.append({"path":str(f.relative_to(work)),"bytes":f.stat().st_size,"sha256":hashlib.file_digest(stream,"sha256").hexdigest()})
(work/"evidence.json").write_text(json.dumps(files,indent=2))
result.check_returncode()
'''
a.out.mkdir(parents=True,exist_ok=True)
(a.out/"worker.py").write_text(header+worker)
(a.out/"kernel-metadata.json").write_text(json.dumps({"id":a.owner+"/"+slug,"title":slug,"code_file":"worker.py","language":"python","kernel_type":"script","is_private":True,"enable_gpu":True,"enable_internet":False,"dataset_sources":[a.dataset],"competition_sources":[],"kernel_sources":[]},indent=2))
(a.out/"submission.json").write_text(json.dumps(receipt,indent=2))
print(a.owner+"/"+slug)
