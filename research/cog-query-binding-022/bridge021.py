"""Run registered 021 controls and 022 candidates on the SAME data contract.

This is a runner/adapter, not a scientific result. It imports immutable 021
data and control model modules from the sibling research directory. All
intermediate comparisons use DEV only; exposed 021 TEST panels are not tuned.
CPU --engineering fits are capped, never scored as scientific evidence.
CUDA fits require a separately approved run/source/quota record, are never
submitted automatically and still require independent GPU admission.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "cog-query-supervision-021"
if not (PARENT/"models.py").is_file() or not (PARENT/"data.py").is_file():
    raise RuntimeError("Missing 021 source. Checkout full PR #162 including its parent.")
from verify_source import assert_pins
assert_pins(PARENT)  # Fail closed before importing or running any 021 implementation.
sys.path.insert(0, str(PARENT))
import data as data021
import models as models021
from model import make_model as delta022
from ablation import make_model as additive022
from commutative import make_model as commutative022
from cog021_controls import make_control as make021control
from factorial021 import make_control as make021factorial

ARMS = ("021_cog", "021_delta", "021_gru", "021_attention",
        "021_ctrl_no_query_write", "021_ctrl_stable_source_address", "021_ctrl_both",
        "021_factorial_pooled_merged", "021_factorial_role_split_only",
        "021_factorial_direct_value_only", "021_factorial_role_and_value",
        "022_delta", "022_additive", "022_commutative")
SEEDS = (10007, 10009, 10037)
FRACTIONS = (0.0, 0.05, 1.0)
PARENT_REVISION = "30c78e181d5de60c13d2c7fa3d92ef2beab8993a"

def make(arm, seed):
    if arm.startswith("021_factorial_"):
        return make021factorial(arm[len("021_factorial_"):],seed,data021.VOCAB_SIZE)
    if arm.startswith("021_ctrl_"):
        return make021control(arm[len("021_ctrl_"):],seed,data021.VOCAB_SIZE)
    if arm.startswith("021_"):
        return models021.make_model(arm[4:],seed,data021.VOCAB_SIZE)
    return {"022_delta":delta022,"022_additive":additive022,
            "022_commutative":commutative022}[arm](data021.VOCAB_SIZE,seed)

def predict(model,batch):
    # No targets/contributors/layout IDs enter the model forward signature.
    return model(*batch.model_inputs())

def loss_for(model,batch,orth):
    out=predict(model,batch)
    answer=F.cross_entropy(out["values"].reshape(-1,8),batch.values.reshape(-1))
    aggregate=F.cross_entropy(out["aggregate"],batch.aggregate)
    support=out["support"].sum()*0.0
    if bool(batch.label_mask.any()):
        selected=out["support"][batch.label_mask]
        support=F.cross_entropy(selected.reshape(-1,batch.k.shape[1]),
                                batch.contributors[batch.label_mask].reshape(-1))
    ortho=(model.orthogonality_loss()*orth
           if hasattr(model,"orthogonality_loss") and orth else out["values"].sum()*0)
    return answer + aggregate + .5*support + ortho

@torch.no_grad()
def evaluate_dev(model,seed,device,records=8,families=32):
    model.eval()
    complete=torch.ones(families,dtype=torch.bool)
    views=[]
    base_support=0
    for view in range(5):
        batch=data021.make_family_batch(seed+300001,families,records,"dev",view,device=device)
        out=predict(model,batch)
        correct=out["values"].argmax(-1).eq(batch.values)
        complete &= correct.all(-1).cpu()
        if view==0:
            base_support=int((out["support"].argmax(-1)==batch.contributors).all(-1).sum())
        views.append({"name":data021.FAMILY_VIEWS[view],
                      "both_right":int(correct.all(-1).sum()),
                      "individual_right":int(correct.sum())})
    return {"split":"dev","records":records,"families":families,
            "strict_complete":int(complete.sum()),"views":views,
            "base_support_pairs_correct":base_support}

def sync(device):
    if str(device).startswith("cuda"): torch.cuda.synchronize(device)

def prefix(model,arm,k,v):
    s=model.encode_prefix(k,v)
    return s if arm.startswith("021_") else s[0]

@torch.no_grad()
def timing(model,arm,seed,device,records=8,repeats=25):
    b=data021.make_family_batch(seed+300002,1,records,"dev",0,device=device)
    k,v,t=b.model_inputs()
    vals=[[],[],[]]
    for i in range(repeats+8):
        sync(device);a=time.perf_counter()
        state=prefix(model,arm,k,v)
        sync(device);b0=time.perf_counter()
        model.answer(state,t)
        sync(device);c=time.perf_counter()
        if i>=8:
            vals[0].append((b0-a)*1000)
            vals[1].append((c-b0)*1000)
            vals[2].append((c-a)*1000)
    if arm.startswith("021_"):
        bytes_state=models021.QueryModel.state_bytes(state)["backing_bytes"]
    else:bytes_state=model.state_bytes(state)
    def metric(x):
        x=sorted(x)
        return {"p50_ms":statistics.median(x),
                "p95_ms":x[max(0,math.ceil(.95*len(x))-1)]}
    return {"prefill":metric(vals[0]),"query":metric(vals[1]),
            "complete":metric(vals[2]),"state_bytes":bytes_state,
            "warmups":8,"repeats":repeats,"excludes":"data generation, job queue and model load"}

def admission(args):
    if args.engineering:
        if args.device!="cpu" or args.steps>8 or args.families>32:
            raise RuntimeError("Engineering is CPU-only with <=8 updates and <=32 DEV families")
        return
    if (not args.device.startswith("cuda") or not torch.cuda.is_available()
        or args.steps!=2700 or args.batch!=32 or args.families!=256
        or args.seed not in SEEDS or args.fraction not in FRACTIONS):
        raise RuntimeError("Scientific mode requires approved T4/CUDA and matched exposure")
    if args.admission is None:
        raise RuntimeError("Independent compute and source approval absent; blocked")
    approved=json.loads(Path(args.admission).read_text())
    if (approved.get("status")!="APPROVED"
        or approved.get("study")!="COG-BIND-022"
        or approved.get("run_id")!=args.run_id
        or approved.get("parent_source_sha")!=PARENT_REVISION
        or approved.get("max_seconds",0)<args.max_seconds):
        raise RuntimeError("Source/run/budget identity not admitted")
    # A local JSON guard is not itself authenticated authority or provider quota.

def run(args):
    admission(args)
    torch.set_num_threads(1)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model=make(args.arm,args.seed).to(args.device)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if abs(params-24000)>240: raise ValueError(f"parameter mismatch: {params}")
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    start=time.monotonic()
    for i in range(args.steps):
        if time.monotonic()-start>args.max_seconds-5:
            raise TimeoutError("budget interrupted; no partial success admitted")
        batch=data021.make_batch(args.seed,i,args.batch,8,"train",args.fraction,
                                 device=args.device)
        model.train()
        opt.zero_grad(set_to_none=True)
        loss=loss_for(model,batch,args.orth_weight)
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    sync(args.device)
    seconds=time.monotonic()-start
    dev={str(n):evaluate_dev(model,args.seed,args.device,n,args.families)
         for n in (8,16)}
    bench={str(n):timing(model,args.arm,args.seed,args.device,n)
           for n in (8,16)}
    args.out.mkdir(parents=True,exist_ok=True)
    checkpoint=args.out/"checkpoint.pt"
    torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),
                "arm":args.arm,"steps":args.steps,"seed":args.seed,
                "engineering_only":args.engineering},checkpoint)
    result={"status":"ENGINEERING_ONLY" if args.engineering else "SCIENTIFIC_UNREVIEWED",
            "qualification":"NOT_GRANTED","parent":PARENT_REVISION,"arm":args.arm,
            "parameters":params,"steps":args.steps,"batch":args.batch,
            "seed":args.seed,"fraction":args.fraction,"orth_weight":args.orth_weight,
            "train_seconds":seconds,"dev":dev,"bench":bench,"run_id":args.run_id,
            "checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    out=args.out/"result.json"
    temporary=out.with_suffix(".tmp")
    with temporary.open("w") as handle:
        json.dump(result,handle,sort_keys=True,indent=2,allow_nan=False)
        handle.flush();os.fsync(handle.fileno())
    os.replace(temporary,out)
    print(json.dumps({"status":result["status"],"arm":args.arm,
                      "params":params,"dev8":dev["8"]["strict_complete"],
                      "dev16":dev["16"]["strict_complete"]}))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--arm",required=True,choices=ARMS)
    p.add_argument("--seed",type=int,default=10007)
    p.add_argument("--fraction",type=float,choices=FRACTIONS,default=.05)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--families",type=int,default=32)
    p.add_argument("--device",default="cpu")
    p.add_argument("--orth-weight",type=float,choices=(0.0,.01),default=0.0)
    p.add_argument("--max-seconds",type=float,default=3600)
    p.add_argument("--admission")
    p.add_argument("--run-id",default="ENGINEERING_ONLY")
    p.add_argument("--engineering",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if min(a.steps,a.batch,a.families)<=0 or a.max_seconds<=0:
        p.error("all budgets and sample counts must be positive")
    run(a)
