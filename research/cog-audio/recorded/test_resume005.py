"""AUDIO-005 engineering fixtures only. No scientific fits or real music."""
import json,pathlib,subprocess,sys,tempfile
import numpy as np,soundfile as sf,torch
from train005 import content_manifest,canonical,digest
from recorded_train import SR,STEMS,ARMS
def same(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b
with tempfile.TemporaryDirectory() as td:
    root=pathlib.Path(td);t=np.arange(SR//2)/SR
    split={"train":["train/a","train/b"],"dev":["train/c"]}
    for j,rel in enumerate(split["train"]+split["dev"]):
        p=root/rel;p.mkdir(parents=True)
        stems=[]
        for k,s in enumerate(STEMS):
            wave=(.03*np.sin(2*np.pi*(k+2)*110*t+j)+.01*np.sin(2*np.pi*(k+3)*53*t)).astype("float32")
            v=np.stack([wave,wave*.8],axis=1);stems.append(v)
            sf.write(p/(s+".wav"),v,SR,subtype="FLOAT")
        sf.write(p/"mixture.wav",np.stack(stems).sum(0),SR,subtype="FLOAT")
    manifest=root/"split.json";manifest.write_text(json.dumps(split));h=digest(canonical(content_manifest(root,split)))
    for arm in ARMS:
        base=[sys.executable,"train005.py","--root",td,"--manifest",str(manifest),"--data-digest",h,
              "--arm",arm,"--seed","11","--steps","4","--batch","1","--seconds",".25",
              "--device","cpu","--engineering-fixture","--checkpoint-every","2"]
        full=root/(arm+"-full");resume=root/(arm+"-resume")
        subprocess.run(base+["--out",str(full)],check=True)
        subprocess.run(base+["--out",str(resume),"--stop-after","2"],check=True)
        subprocess.run(base+["--out",str(resume),"--resume",str(resume/"step_2.pt")],check=True)
        a=torch.load(full/"step_4.pt",map_location="cpu",weights_only=True)
        b=torch.load(resume/"step_4.pt",map_location="cpu",weights_only=True)
        assert a["plan_id"]==b["plan_id"]
        for k in ("model","optimizer","torch_rng","python_rng"):assert same(a[k],b[k]),(arm,k)
        for x,y in zip(a["history"],b["history"]):
            assert all(x[k]==y[k] for k in ("step","loss","grad_norm","crops")),(arm,x["step"])
        aj=json.loads((full/"step_4.json").read_text());bj=json.loads((resume/"step_4.json").read_text())
        assert aj["dev"]==bj["dev"]
        print("EXACT RESUME PASS",arm,flush=True)
    invalid=base.copy();invalid[invalid.index("--data-digest")+1]="0"*64
    assert subprocess.run(invalid+["--out",str(root/"invalid")],capture_output=True).returncode!=0
    assert not (root/"invalid").exists()
    invalid=base.copy();invalid.remove("--engineering-fixture")
    assert subprocess.run(invalid+["--out",str(root/"invalid")],capture_output=True).returncode!=0
    print("DATA IDENTITY AND SCIENTIFIC CPU REFUSAL PASS",flush=True)
