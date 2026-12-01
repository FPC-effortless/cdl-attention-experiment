"""AUDIO-005 resumable 1M trainer; archived model untouched.
Scientific launch requires official split, exact content digest, CUDA, a frozen plan.
Engineering fixtures are explicitly labeled and cannot qualify a result.
"""
import argparse, hashlib, json, os, pathlib, random, time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import soundfile as sf
import torch
import recorded_train as r
import backbone001 as b

def digest(x):
    return hashlib.sha256(x).hexdigest()
def filehash(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def atomic_json(p,x):
    q=p.with_suffix(p.suffix+".tmp")
    q.write_bytes(canonical(x)); os.replace(q,p)
def atomic_save(p,x):
    q=p.with_suffix(p.suffix+".tmp")
    torch.save(x,q); os.replace(q,p)

def content_manifest(root, split):
    rows=[]
    for rel in sorted(split["train"]+split["dev"]):
        for stem in (*r.STEMS,"mixture"):
            path=root/rel/(stem+".wav")
            assert path.resolve().is_relative_to((root/"train").resolve())
            rows.append({"path":rel+"/"+stem+".wav","bytes":path.stat().st_size,"sha256":filehash(path)})
    return rows

def crop(entry,n,rng):
    rel,fs,length=entry
    assert length>=n, f"too short: {rel}"
    start=int(rng.integers(length-n+1))
    def read(p):
        q,sr=sf.read(str(p),start=start,frames=n,dtype="float32",always_2d=True)
        assert sr==r.SR and q.shape==(n,2) and np.isfinite(q).all(), rel
        return q.T.copy()
    stems=np.stack([read(f) for f in fs]);mix=read(fs[0].parent/"mixture.wav")
    residual=mix-stems.sum(0)
    relative=float(np.linalg.norm(residual)/(np.linalg.norm(mix)+1e-8))
    # Real delivered mixture is the input, not an oracle sum.
    assert relative<=0.03, f"mixture/stem discrepancy {relative}: {rel}"
    return stems,mix,{"track":rel,"start":start,"frames":n,"relative_mixture_residual":relative}

def eval_dev(model,entries,n,device):
    model.eval(); rows=[];rng=np.random.default_rng(7001)
    with torch.no_grad():
        for entry in entries:
            for j in range(2):
                y,x,c=crop(entry,n,rng)
                y=torch.from_numpy(y[None]).to(device);x=torch.from_numpy(x[None]).to(device)
                z=r.stft(x);m,_=model(r.features(z));p=r.recon(r.estimates(m,z),n)
                flat=y.flatten(2);pred=p.flatten(2)
                active=flat.square().mean(-1)[0]>1e-7
                si=b.sisdr(pred,flat)[0];sdr=10*torch.log10((flat.square().sum(-1)[0]+1e-8)/((pred-flat).square().sum(-1)[0]+1e-8))
                rows.append(dict(c,crop=j,si_sdr=[float(v) if bool(a) else None for v,a in zip(si,active)],
                    sdr=[float(v) if bool(a) else None for v,a in zip(sdr,active)],
                    silent_pred_rms=[None if bool(a) else float(v.square().mean().sqrt()) for v,a in zip(pred[0],active)],
                    mixture_max_error=float((p.sum(1)-x).abs().max())))
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=pathlib.Path,required=True);p.add_argument("--manifest",type=pathlib.Path,required=True)
    p.add_argument("--data-digest",required=True);p.add_argument("--arm",choices=r.ARMS,required=True)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--steps",type=int,required=True)
    p.add_argument("--stop-after",type=int);p.add_argument("--batch",type=int,default=4)
    p.add_argument("--seconds",type=float,default=4);p.add_argument("--checkpoint-every",type=int,default=500)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda");p.add_argument("--out",type=pathlib.Path,required=True)
    p.add_argument("--resume",type=pathlib.Path);p.add_argument("--engineering-fixture",action="store_true")
    a=p.parse_args();n=int(a.seconds*r.SR);end=a.stop_after or a.steps
    assert 0<end<=a.steps and a.batch>0 and n>r.FFT and a.checkpoint_every>0
    assert a.engineering_fixture or a.device=="cuda","scientific training requires CUDA in this campaign"
    assert a.device!="cuda" or torch.cuda.is_available(),"CUDA required; no CPU fallback"
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(a.seed);random.seed(a.seed)
    split=json.loads(a.manifest.read_text());ds=r.manifest(a.root,a.manifest)
    if not a.engineering_fixture:
        from subprocess import run
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            check=pathlib.Path(d)/"official.json"
            run([os.sys.executable,str(pathlib.Path(__file__).with_name("make_musdb_manifest.py")),"--root",str(a.root),"--out",str(check)],check=True)
            official=json.loads(check.read_text())
            assert split["train"]==official["train"] and split["dev"]==official["dev"],"not official ordered split"
    for items in ds.values():
        for rel,fs,length in items:
            info=sf.info(str(fs[0].parent/"mixture.wav"))
            assert (info.samplerate,info.channels,info.frames)==(r.SR,2,length),rel
    rows=content_manifest(a.root,split);data_digest=digest(canonical(rows))
    assert data_digest==a.data_digest,"dataset content mismatch"
    here=pathlib.Path(__file__).parent
    source={f:filehash(here/f) for f in ("train005.py","recorded_train.py","backbone001.py","make_musdb_manifest.py")}
    device=torch.device(a.device)
    model,ff=r.matched(a.arm,1000000);model=model.to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001)
    plan=dict(arm=a.arm,seed=a.seed,steps=a.steps,batch=a.batch,frames=n,checkpoint_every=a.checkpoint_every,
        data_digest=data_digest,split_digest=digest(canonical(split)),source=source,device=a.device,
        torch=str(torch.__version__),numpy=np.__version__,soundfile=sf.__version__,params=b.num(model),
        accelerator=torch.cuda.get_device_name(0) if a.device=="cuda" else "cpu",engineering=a.engineering_fixture)
    plan_id=digest(canonical(plan));start=0;history=[]
    if a.resume:
        ck=torch.load(a.resume,map_location="cpu",weights_only=True)
        assert ck["plan_id"]==plan_id,"resume plan/source/data/environment mismatch"
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
        torch.random.set_rng_state(ck["torch_rng"])
        if a.device=="cuda":torch.cuda.set_rng_state_all(ck["cuda_rng"])
        random.setstate(ck["python_rng"])
        start=ck["step"];history=ck["history"]
        assert len(history)==start and start<end
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/"plan.json").exists():
        assert json.loads((a.out/"plan.json").read_text())==plan
        assert a.resume and not any(int(f.stem.split("_")[-1])>start for f in a.out.glob("step_*.pt")),"refuse rollback or overwrite"
    atomic_json(a.out/"plan.json",plan);atomic_json(a.out/"data-manifest.json",rows)
    for step in range(start+1,end+1):
        model.train();rng=np.random.default_rng(np.random.SeedSequence([a.seed,step,100]))
        clips=[crop(ds["train"][int(rng.integers(len(ds["train"])))],n,rng) for _ in range(a.batch)]
        y=torch.from_numpy(np.stack([v[0] for v in clips])).to(device);x=torch.from_numpy(np.stack([v[1] for v in clips])).to(device)
        if a.device=="cuda":torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter();ref=r.stft(y);z=r.stft(x);mask,_=model(r.features(z))
        loss=((r.estimates(mask,z)-ref).abs().mean((2,3,4))/(ref.abs().mean((2,3,4))+.01)).mean()
        assert torch.isfinite(loss),"nonfinite loss"
        opt.zero_grad();loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        if a.device=="cuda":torch.cuda.synchronize()
        history.append({"step":step,"loss":float(loss.detach()),"grad_norm":float(norm),"crops":[v[2] for v in clips],
            "compute_seconds":time.perf_counter()-t,"peak_cuda_bytes":torch.cuda.max_memory_allocated() if a.device=="cuda" else None})
        if step%a.checkpoint_every==0 or step==end:
            dev=eval_dev(model,ds["dev"],n,device)
            ck=dict(plan_id=plan_id,step=step,kind=a.arm,ff=ff,model=model.state_dict(),optimizer=opt.state_dict(),
                torch_rng=torch.random.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if a.device=="cuda" else [],
                python_rng=random.getstate(),history=history)
            target=a.out/f"step_{step}.pt";assert not target.exists()
            atomic_save(target,ck)
            atomic_json(a.out/f"step_{step}.json",{"plan_id":plan_id,"step":step,"checkpoint_sha256":filehash(target),"dev":dev,"history":history,
                "complete":step==a.steps,"purpose":"engineering only" if a.engineering_fixture else "research"})
            print("CHECKPOINT",step,plan_id,flush=True)
    atomic_json(a.out/"status.json",{"step":end,"planned_steps":a.steps,"complete":end==a.steps,"engineering":a.engineering_fixture,"plan_id":plan_id})
if __name__=="__main__":main()
