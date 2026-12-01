"""Matched calibration trainer. CLI refuses unreviewed, fixture, or unbound data.
No official TEST or paid compute dispatch. Only admitted calibration arms.
"""
import argparse, json, math, os, platform, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from corpus import read,write,sha,verify_pack,require
from models import build,logits,parameters
HERE=Path(__file__).resolve().parent

def code_lock():
    names=("corpus.py","models.py","train.py","vendor/cog009.py","vendor/nanogpt.py")
    return {n:sha(HERE/n) for n in names}

def campaign_lock(campaign_path,admission_path,run_id,recipe_path,pack_path,device,microbatch,threads,steps):
    c=read(campaign_path);ad=read(admission_path)
    require(c.get("status")=="APPROVED" and all(isinstance(c.get(k),str) and c[k].strip() for k in ("campaign_id","reviewer","compute_authority","resource_receipt")),"campaign not admitted")
    common={"recipe_sha256":sha(recipe_path),"pack_sha256":sha(pack_path),"code":code_lock(),"device":device,"microbatch":microbatch,"threads":threads,"max_updates":steps}
    for k,v in common.items(): require(c.get(k)==v,"campaign mismatch: "+k)
    require(ad.get("status")=="APPROVED" and ad.get("run_id")==run_id and ad.get("campaign_sha256")==sha(campaign_path) and all(isinstance(ad.get(k),str) and ad[k].strip() for k in ("reviewer","resource_receipt")),"run admission mismatch")
    require(isinstance(c.get("peak_lr"),(int,float)) and not isinstance(c["peak_lr"],bool) and math.isfinite(c["peak_lr"]) and c["peak_lr"]>0,"invalid shared LR")
    return dict(common,campaign_id=c["campaign_id"],campaign_sha256=sha(campaign_path),admission_sha256=sha(admission_path),run_id=run_id,peak_lr=c["peak_lr"])

def rate(i,steps,peak):
    warm=max(1,round(steps*.02)); decay=max(1,round(steps*.10))
    if i<warm:return peak*(i+1)/warm
    if i<steps-decay:return peak
    return peak*(1-.9*(i-(steps-decay)+1)/decay)

def checkpoint(out,step,model,opt,lock,curve,elapsed):
    p=out/f"checkpoint-{step:06d}.pt";tmp=p.with_suffix(".tmp")
    require(not p.exists(),"checkpoint already exists")
    cp={"step":step,"lock":lock,"model":model.state_dict(),"optimizer":opt.state_dict(),"cpu_rng":torch.get_rng_state(),
        "cuda_rng":torch.cuda.get_rng_state_all() if lock["device"].startswith("cuda") else [],"curve":curve,"train_seconds":elapsed}
    torch.save(cp,tmp);os.replace(tmp,p)
    receipt=p.with_suffix(".json");rtmp=receipt.with_suffix(".tmp")
    write(rtmp,{"sha256":sha(p),"step":step,"lock":lock});os.replace(rtmp,receipt);return p

def restore(p,model,opt,lock,steps):
    p=Path(p);receipt=read(p.with_suffix(".json"));require(receipt["sha256"]==sha(p) and receipt["lock"]==lock,"resume receipt mismatch")
    cp=torch.load(p,map_location="cpu",weights_only=True)
    require(cp["lock"]==lock and cp["step"]==receipt["step"] and 0<=cp["step"]<=steps,"resume checkpoint mismatch")
    model.load_state_dict(cp["model"]);opt.load_state_dict(cp["optimizer"]);torch.set_rng_state(cp["cpu_rng"])
    if lock["device"].startswith("cuda"):torch.cuda.set_rng_state_all(cp["cuda_rng"])
    return cp

@torch.no_grad()
def dev(model,root,m,device):
    model.eval();t=m["context"];n=m["rows"]["dev"]
    raw=np.memmap(root/"dev.bin",dtype=np.uint8,mode="r",shape=(n,t+1))
    lengths=np.load(root/"dev_lengths.npy",allow_pickle=False);docs=np.load(root/"dev_docs.npy",allow_pickle=False)
    total=0;loss_sum=0.;correct=0;stats={}
    for i in range(0,n,4):
        a=torch.from_numpy(np.asarray(raw[i:i+4],dtype=np.int64)).to(device)
        y=a[:,1:].clone();mask=torch.arange(t,device=device)[None,:]<torch.from_numpy(lengths[i:i+4]).to(device)[:,None]
        y.masked_fill_(~mask,-100);z=logits(model,a[:,:-1])
        l=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100,reduction="none").reshape_as(y)
        if not torch.isfinite(l).all():raise ValueError("nonfinite development loss")
        ok=(z.argmax(-1)==y)&mask
        for j,(ls,cs,ns) in enumerate(zip(l.sum(-1).tolist(),ok.sum(-1).tolist(),mask.sum(-1).tolist())):
            v=stats.setdefault(str(int(docs[i+j])),[0.,0,0]);v[0]+=ls;v[1]+=cs;v[2]+=ns;loss_sum+=ls;correct+=cs;total+=ns
    require(total==m["dev_targets"],"development exposure mismatch")
    return {"bpb":loss_sum/(total*math.log(2)),"accuracy":correct/total,"targets":total,"per_document":stats}

def run(a):
    r=read(a.recipe);root=Path(a.data);out=Path(a.out);m=verify_pack(root,a.recipe)
    require(m["scale"]=="calibration" and not m["fixture"] and m.get("data_admission")=="APPROVED","unadmitted scale or candidate/fixture data")
    require(r.get("status")!="CANDIDATE_ONLY_NOT_ADMITTED","candidate recipe cannot train")
    arms=[v for v in r["runs"] if v["id"]==a.run_id];require(len(arms)==1,"unregistered run")
    run=arms[0];t,b,steps=m["context"],m["batch"],m["steps"]
    require(a.device=="cpu" or a.device.startswith("cuda"),"unsupported device")
    require(a.microbatch>0 and b%a.microbatch==0 and a.threads>0,"invalid microbatch or threads")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True)
    lock=campaign_lock(a.campaign,a.admission,a.run_id,a.recipe,root/"manifest.json",a.device,a.microbatch,a.threads,steps)
    lock.update(torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),device_name=torch.cuda.get_device_name(a.device) if a.device.startswith("cuda") else platform.processor())
    model=build(run["arm"],run["seed"],t).to(a.device);n=parameters(model)
    require(abs(n-1080000)/1080000<=.02,"parameter mismatch")
    opt=torch.optim.AdamW([{"params":[p for p in model.parameters() if p.ndim>=2],"weight_decay":.1},{"params":[p for p in model.parameters() if p.ndim<2],"weight_decay":0.}],lr=lock["peak_lr"],betas=(.9,.95),eps=1e-8)
    order_path=root/f'{run["recipe"]}-{run["seed"]}.npy';order=np.load(order_path,allow_pickle=False)
    lock["order_sha256"]=sha(order_path);lock["parameter_count"]=n
    start=0;curve=[];elapsed=0.
    if a.resume:
        if out.exists():
            require((out/"lock.json").exists() and read(out/"lock.json")==lock and not (out/"terminal.json").exists(),"output custody mismatch or already terminal")
        cp=restore(a.resume,model,opt,lock,steps)
        start=cp["step"];curve=cp["curve"];elapsed=cp["train_seconds"]
        require(len(curve)==start and (start==0 or curve[-1]["targets"]==start*b*t),"curve exposure mismatch")
    else:require(not out.exists(),"refuse overwrite")
    out.mkdir(parents=True,exist_ok=True);write(out/"lock.json",lock)
    raw=np.memmap(root/"train.bin",dtype=np.uint8,mode="r",shape=(m["rows"]["train"],t+1))
    for i in range(start,steps):
        model.train();opt.zero_grad(set_to_none=True);begin=time.monotonic()
        batch=torch.from_numpy(np.asarray(raw[order[i*b:(i+1)*b]],dtype=np.int64)).to(a.device);loss_value=0.
        for x in batch.split(a.microbatch):
            loss=F.cross_entropy(logits(model,x[:,:-1]).flatten(0,1),x[:,1:].flatten())*(len(x)/b)
            if not torch.isfinite(loss):raise ValueError("nonfinite loss")
            loss.backward();loss_value+=loss.detach().item()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True).item()
        lr=rate(i,steps,lock["peak_lr"])
        for g in opt.param_groups:g["lr"]=lr
        opt.step()
        if a.device.startswith("cuda"):torch.cuda.synchronize()
        elapsed+=time.monotonic()-begin
        curve.append({"step":i+1,"loss":loss_value,"preclip_norm":gn,"lr":lr,"targets":(i+1)*b*t})
        if (i+1)%256==0:print(json.dumps(curve[-1]),flush=True)
        if (i+1)%1024==0 or i+1==steps:
            checkpoint(out,i+1,model,opt,lock,curve,elapsed)
    result=dev(model,root,m,a.device);write(out/"development.json",result);write(out/"curve.json",curve)
    p=out/"model.safetensors";temp=p.with_suffix(".tmp")
    save_file({k:v.detach().cpu().contiguous().clone() for k,v in model.state_dict().items()},str(temp));os.replace(temp,p)
    write(out/"terminal.json",{"status":"TRAIN_BUDGET_COMPLETE_DEV_ONLY","run_id":a.run_id,"targets":steps*b*t,"weights_sha256":sha(p),"lock":lock,"train_seconds":elapsed,"dev_bpb":result["bpb"]})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("recipe","data","campaign","admission","run-id","out"):p.add_argument("--"+k,required=True)
    p.add_argument("--device",default="cpu");p.add_argument("--threads",type=int,default=4);p.add_argument("--microbatch",type=int,default=4);p.add_argument("--resume");run(p.parse_args())
