"""Matched random-token direct lookup diagnostic for the COG Transformer arms."""
import argparse
import hashlib
import itertools
import json
import math
import platform
import random
import time
from pathlib import Path

KEYS = range(16, 112)
VALUES = range(112, 176)
NOISE = range(176, 256)
RECORD, QUERY = 2, 3
ARMS = dict(gqa=("gqa",2), gqa_frontend=("gqa_frontend",2), native=("native",2),
            hybrid_full=("hybrid_full",2), hybrid_local=("hybrid_local",2),
            hybrid_fifo=("hybrid_fifo",2), assisted_hard=("hybrid_assisted_hard",2),
            assisted_fade=("hybrid_assisted",2), fifo_k8=("hybrid_fifo",8),
            assisted_k8=("hybrid_assisted",8))


def episode(r, length, pairs, queries, marked=True):
    # Distinct keys and values within each world; assignments randomized anew.
    stride = 3 if marked else 2
    q0 = length - 2*queries
    if not 2 <= pairs <= len(VALUES) or not 1 <= queries <= pairs or q0 < pairs*stride:
        raise ValueError("invalid episode geometry")
    x = r.choices(NOISE, k=length)
    kk, vv = r.sample(KEYS, pairs), r.sample(VALUES, pairs)
    pps = sorted(r.sample(range(q0//stride), pairs))
    order = r.sample(range(pairs), queries)
    pos = []
    for i, p in enumerate(pps):
        pos.append(p*stride+stride-1)
        x[p*stride:(p+1)*stride] = ([RECORD] if marked else []) + [kk[i], vv[i]]
    qpos = [q0+2*j+1 for j in range(queries)]
    x[q0:] = list(itertools.chain.from_iterable((QUERY, kk[i]) for i in order))
    # Counterfactual: swap a queried value with a different existing value.
    # Same histogram, keys, locations and queries. All query targets are recomputed.
    i = order[0]
    j = next(v for v in range(pairs) if v not in order) if queries < pairs else order[1]
    x2 = x.copy()
    x2[pos[i]], x2[pos[j]] = x2[pos[j]], x2[pos[i]]
    y, y2 = [x[pos[k]] for k in order], [x2[pos[k]] for k in order]
    age = [qpos[n]-pos[k] for n,k in enumerate(order)]
    recent = x[pos[-1]]
    return x, x2, qpos, y, y2, age, recent


def selfcheck():
    h = hashlib.sha256()
    for length,pairs,q,marked in itertools.product((256,768,3072),(4,16,32),(1,4),(False,True)):
        for i in range(12):
            x,z,ps,y,w,age,_ = episode(random.Random(i+991+length),length,pairs,q,marked)
            assert len(x)==length and sorted(x)==sorted(z)
            assert sum(a!=b for a,b in zip(x,z))==2 and y[0]!=w[0]
            assert sorted(ps)==ps and min(age)>0
            for a,b,idx in zip(y,w,ps):
                key=x[idx]; assert key==z[idx] and key in KEYS
                px=x[:ps[0]-1].index(key)
                assert x[px+1]==a and z[px+1]==b
            h.update(bytes(x)); h.update(bytes(z))
    return h.hexdigest()


def experiment(args):
    import torch
    import torch.nn.functional as F
    from model import build, count, state_bytes

    dev=torch.device(args.device)
    torch.set_num_threads(args.threads)
    mode,k = ARMS[args.arm]
    m=build(mode,seed=args.seed,target=args.params,d=64,depth=4,heads=4,kv_heads=2,
            stride=2,topk=k).to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
    # Same paired training seed produces the same plan for every arm.
    # Test worlds generated with independent seeds, shared across model seeds.
    rng=random.Random(200000+args.seed)
    train_hash=hashlib.sha256()
    train_pixels=0
    train_queries=0
    training=[]
    by_length={}
    start=time.perf_counter()

    def tensor(v): return torch.tensor(v,dtype=torch.long,device=dev)
    def forward(records, cf=False):
        x=tensor([r[int(cf)] for r in records])
        pos=tensor([r[2] for r in records])
        t=tensor([r[4 if cf else 3] for r in records])
        pred=m(x)[torch.arange(x.size(0),device=dev)[:,None],pos]
        return pred,t

    for step in range(1,args.steps+1):
        length=rng.choice([128,256,768])
        counts=[4,8,16] if length==128 else [4,16,32]
        pairs=rng.choice(counts); q=rng.choice([1, min(4,pairs)])
        marked=bool(rng.randrange(2))
        rows=[episode(rng,length,pairs,q,marked) for _ in range(args.batch)]
        for r in rows: train_hash.update(bytes(r[0])); train_hash.update(bytes(r[3]))
        pred,y=forward(rows)
        loss=F.cross_entropy(pred.flatten(0,1),y.flatten())
        if not torch.isfinite(loss): raise RuntimeError("nonfinite loss")
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
        train_pixels+=length*args.batch;train_queries+=q*args.batch
        by_length[length]=by_length.get(length,0)+1
        if step==1 or step%100==0 or step==args.steps:
            training.append(dict(step=step,loss=float(loss),train_bytes=train_pixels,supervised_queries=train_queries,
                                 train_seconds=time.perf_counter()-start))
            print(json.dumps(training[-1]),flush=True)
    if dev.type=="cuda": torch.cuda.synchronize()
    train_s=time.perf_counter()-start
    m.eval(); metrics=[]; ah=hashlib.sha256()
    with torch.inference_mode():
        for length,pairs,q,marked in itertools.product((256,768,3072),(4,16,32),(1,4),(False,True)):
            if args.quick and (length!=256 or pairs!=4 or q!=1 or not marked): continue
            cr=random.Random(600013+length*9871+pairs*113+q*7+int(marked))
            n=c=full=pair_ok=bind=recency=rec_n=0
            e=0.
            buckets={z:[0,0] for z in ("near","archive_range","far")}
            for offset in range(0,args.eval_worlds,args.eval_batch):
                rows=[episode(cr,length,pairs,q,marked) for _ in range(min(args.eval_batch,args.eval_worlds-offset))]
                for row in rows: ah.update(bytes(row[0]));ah.update(bytes(row[1]))
                logits,y=forward(rows); alt,y2=forward(rows,True)
                lo,hi=min(VALUES),max(VALUES)+1
                pr=logits[:,:,lo:hi].argmax(-1)+lo
                pa=alt[:,:,lo:hi].argmax(-1)+lo
                correct=(pr==y)
                c+=int(correct.sum());full+=int((logits.argmax(-1)==y).sum())
                n+=y.numel()
                pair_ok+=int((correct.all(dim=1)).sum())
                bind+=int((correct[:,0]&(pa[:,0]==y2[:,0])).sum())
                e+=float(F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="sum"))
                for row,corr in zip(rows,correct.tolist()):
                    for dist,ans,ok in zip(row[5],row[3],corr):
                        z="near" if dist<=512 else "archive_range" if dist<=2560 else "far"
                        buckets[z][0]+=int(ok); buckets[z][1]+=1
                        recency+=int(ans==row[6]);rec_n+=1
            prefix=tensor([rows[0][0][:-2*q]])
            _,state=m(prefix,carry=True)
            metrics.append(dict(length=length,pairs=pairs,queries=q,marked=marked,worlds=args.eval_worlds,
                                closed_vocab_correct=c, full_vocab_correct=full,query_count=n,
                                all_queries_correct=pair_ok, first_query_swap_both_correct=bind,
                                recency_correct=recency,recency_queries=rec_n,cross_entropy=e/n,
                                age_distance_buckets=buckets,prefix_state_bytes=state_bytes(state)))
    out=dict(scope="synthetic direct lookup; no semantic or reasoning claim; timing unpaired across hosts",
             args=vars(args),mode=mode,k=k,params=count(m),model_layout=m.kinds,seed=args.seed,
             train_bytes=train_pixels,supervised_queries=train_queries,train_seconds=train_s,updates_by_length=by_length,
             train_sha256=train_hash.hexdigest(),heldout_sha256=ah.hexdigest(),
             fixture_sha256=selfcheck(),torch=torch.__version__,cpu=platform.processor(),curves=training,rows=metrics)
    Path(args.out).write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selfcheck",action="store_true");p.add_argument("--quick",action="store_true")
    p.add_argument("--arm",choices=ARMS,default="native");p.add_argument("--seed",type=int,default=17)
    p.add_argument("--steps",type=int,default=800);p.add_argument("--batch",type=int,default=8)
    p.add_argument("--eval-worlds",type=int,default=96);p.add_argument("--eval-batch",type=int,default=4)
    p.add_argument("--params",type=int,default=220000);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--device",default="cpu");p.add_argument("--out",default="lookup.json")
    a=p.parse_args()
    if a.selfcheck: print(selfcheck())
    else: experiment(a)
