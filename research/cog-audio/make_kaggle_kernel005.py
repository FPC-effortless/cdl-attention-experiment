"""Build a private AUDIO-005 GPU calibration kernel from a pinned Git commit.
Do not upload unauthorized data. This command does NOT consume GPU quota or submit a kernel.
"""
import argparse,hashlib,json,pathlib,re,subprocess
p=argparse.ArgumentParser()
p.add_argument("--owner",required=True);p.add_argument("--dataset",required=True)
p.add_argument("--dataset-version",type=int,required=True)
p.add_argument("--data-root",required=True);p.add_argument("--data-digest",required=True)
p.add_argument("--commit",required=True);p.add_argument("--arm",choices=["band-HH","band-U","band-GRU","band-GQA"],required=True)
p.add_argument("--out",type=pathlib.Path,required=True);a=p.parse_args()
assert re.fullmatch(r"[A-Za-z0-9_-]+",a.owner)
assert re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+",a.dataset)
assert a.dataset_version>0
assert re.fullmatch(r"[0-9a-f]{64}",a.data_digest)
assert re.fullmatch(r"[0-9a-f]{40}",a.commit)
root=pathlib.PurePosixPath(a.data_root)
assert root.is_absolute() and root.is_relative_to("/kaggle/input") and ".." not in root.parts
here=pathlib.Path(__file__).resolve().parent
def get(path):
    return subprocess.check_output(["git","-C",str(here),"show",a.commit+":"+path])
names=("backbone001.py","recorded_train.py","make_musdb_manifest.py","train005.py")
sources={f:get("research/cog-audio/recorded/"+f) for f in names}
index=json.loads(get("research/cog-audio/archive-index.json"))
for name in names[:-1]:
    assert hashlib.sha256(sources[name]).hexdigest()==index["recorded_source_sha256"][name]
hashes={f:hashlib.sha256(v).hexdigest() for f,v in sources.items()}
receipt=dict(commit=a.commit,source_hashes=hashes,arm=a.arm,seed=11,params=1000000,steps=20,
    batch=4,seconds=4,purpose="GPU engineering calibration ONLY; not a scientific endpoint",
    dataset=a.dataset,dataset_version_requested=a.dataset_version,data_root=a.data_root,data_digest=a.data_digest)
header="import pathlib,hashlib,json,subprocess,sys,torch\n"
header+="receipt="+repr(receipt)+"\nsources="+repr({f:v.decode("utf-8") for f,v in sources.items()})+"\n"
worker=r'''
work=pathlib.Path("/kaggle/working")
assert torch.cuda.is_available(),"CUDA required; no CPU fallback"
src=work/"audio005_source";src.mkdir(exist_ok=False)
for name,code in sources.items():
    data=code.encode("utf-8");assert hashlib.sha256(data).hexdigest()==receipt["source_hashes"][name]
    (src/name).write_bytes(data)
(work/"launch_receipt.json").write_text(json.dumps(receipt,indent=2))
(work/"environment.json").write_text(json.dumps(dict(torch=str(torch.__version__),cuda=torch.version.cuda,
    devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]),indent=2))
root=pathlib.Path(receipt["data_root"]);split=work/"official_split.json"
cmd=[sys.executable,str(src/"make_musdb_manifest.py"),"--root",str(root),"--out",str(split)]
train=[sys.executable,str(src/"train005.py"),"--root",str(root),"--manifest",str(split),
    "--data-digest",receipt["data_digest"],"--arm",receipt["arm"],"--seed","11","--steps","20",
    "--batch","4","--seconds","4","--device","cuda","--checkpoint-every","20","--out",str(work/"results")]
code=1
try:
    with (work/"training.log").open("w") as log:
        subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
        result=subprocess.run(train,stdout=log,stderr=subprocess.STDOUT)
        code=result.returncode
finally:
    (work/"exit.json").write_text(json.dumps(dict(returncode=code,purpose=receipt["purpose"]),indent=2))
    evidence=[]
    for f in sorted(work.rglob("*")):
        if f.is_file() and f.name!="evidence.json":
            with f.open("rb") as fd: h=hashlib.file_digest(fd,"sha256").hexdigest()
            evidence.append(dict(path=str(f.relative_to(work)),bytes=f.stat().st_size,sha256=h))
    (work/"evidence.json").write_text(json.dumps(evidence,indent=2))
assert code==0,"calibration failed; inspect private training.log"
'''
slug="cog-audio-005-v2-cal-"+a.arm.lower()+"-"+a.commit[:8]
a.out.mkdir(parents=True,exist_ok=False)
script=header+worker
compile(script,"worker.py","exec")
(a.out/"worker.py").write_bytes(script.encode())
(a.out/"kernel-metadata.json").write_text(json.dumps(dict(id=a.owner+"/"+slug,title=slug,code_file="worker.py",
    language="python",kernel_type="script",is_private=True,enable_gpu=True,enable_internet=False,
    dataset_sources=[a.dataset],competition_sources=[],kernel_sources=[]),indent=2))
(a.out/"launch_receipt.json").write_text(json.dumps(receipt,indent=2))
print("Prepared private calibration only:",a.owner+"/"+slug)
