"""Matched CPU microbenchmark, not an accuracy/serving or CUDA result."""
from __future__ import annotations
import argparse
import json
import random
import statistics
import time
import torch
from model import make_model as make_delta
from ablation import make_model as make_additive
from commutative import make_model as make_commutative

def summary(samples):
    ordered=sorted(samples)
    return {"p50_ms":statistics.median(ordered),
            "p95_ms":ordered[max(0,int(.95*len(ordered))-1)]}

def run(records, rounds=100):
    rng=torch.Generator().manual_seed(555)
    k=torch.rand(1,16,generator=rng).argsort(-1)[:,:records]
    v=torch.randint(8,(1,records),generator=rng)
    q=torch.randint(1,27,(1,10),generator=rng)
    models={"delta":make_delta(27,51).eval(),
            "additive_control":make_additive(27,51).eval(),
            "commutative":make_commutative(27,51).eval()}
    numbers={n:{"prefill":[],"query":[],"whole":[]} for n in models}
    order=random.Random(20261204+records)
    with torch.inference_mode():
        for _ in range(30):
            for m in models.values():
                s,_=m.encode_prefix(k,v)
                m.answer(s,q)
        for _ in range(rounds):
            names=list(models)
            order.shuffle(names)
            for name in names:
                m=models[name]
                t0=time.perf_counter_ns()
                s,_=m.encode_prefix(k,v)
                t1=time.perf_counter_ns()
                m.answer(s,q)
                t2=time.perf_counter_ns()
                numbers[name]["prefill"].append((t1-t0)/1e6)
                numbers[name]["query"].append((t2-t1)/1e6)
                numbers[name]["whole"].append((t2-t0)/1e6)
    return {name:{"params":sum(p.numel() for p in m.parameters()),
                  "state_bytes":m.state_bytes(m.encode_prefix(k,v)[0]),
                  **{phase:summary(numbers[name][phase]) for phase in ("prefill","query","whole")}}
            for name,m in models.items()}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--rounds",type=int,default=100)
    args=p.parse_args()
    if args.rounds<10: p.error("Use at least 10 paired randomized rounds")
    torch.set_num_threads(1)
    result={"scope":"CPU-only, PyTorch eager, random untrained weights, one thread; same typed input, matched parameters, randomized arm order",
            "torch_version":torch.__version__,"rounds":args.rounds,
            "not_measured":["GPU speed","quality","real language","tokenization","model load","energy"],
            "records_8":run(8,args.rounds),"records_16":run(16,args.rounds)}
    print(json.dumps(result,indent=2))
