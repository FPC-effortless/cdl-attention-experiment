"""Opt-in diagnostic experiment: recency chooses within a fixed archive score tie band."""
import argparse,contextlib,inspect,json,platform,random,statistics,textwrap,time
from pathlib import Path
import torch
import diagnose_streaming as d
import portability_replay as p
from model import GQA
from train import load,batch

MARGIN=1e-5
CUTS=(575,2051,2625)

def stable_archive_ids(score,ids):
    """Only reconsider the kth boundary when its gap falls within the fixed margin."""
    k=ids.size(-1);n=score.size(-1)
    if n<=k:
        return ids
    s=score.topk(k+1,dim=-1).values
    cutoff=s[...,k-1:k]
    ambiguous=cutoff-s[...,k:k+1]<=MARGIN
    core=score>cutoff+MARGIN
    border=(score>=cutoff-MARGIN) & ~core
    recency=torch.arange(n,device=score.device,dtype=score.dtype)/n
    factor=(score.amax(-1,keepdim=True)-score.amin(-1,keepdim=True)).clamp_min(1e-12)
    priority=torch.where(core,2+(score-score.amin(-1,keepdim=True))/factor,
                         torch.where(border,recency,torch.full_like(score,float('-inf'))))
    stable=priority.topk(k,dim=-1).indices
    return torch.where(ambiguous,stable,ids)

@contextlib.contextmanager
def hooks_with_policy():
    original=d.Recorder
    class ExperimentalRecorder(original):
        def record_choice(self,blk,score,idx):
            return super().record_choice(blk,score,stable_archive_ids(score,idx))
    d.Recorder=ExperimentalRecorder
    try:yield
    finally:d.Recorder=original

@contextlib.contextmanager
def timed_policy(enabled):
    if not enabled:
        yield;return
    fn=GQA.recall_attention
    needle="ids = score.topk(n,dim=-1).indices"
    src=textwrap.dedent(inspect.getsource(fn))
    if src.count(needle)!=1:raise ValueError("reference implementation changed")
    namespace=dict(fn.__globals__)|{"choose":stable_archive_ids}
    exec(src.replace(needle,needle+"\n        ids = choose(score,ids)"),namespace)
    GQA.recall_attention=namespace[fn.__name__]
    try:yield
    finally:GQA.recall_attention=fn

def structural_coverage(old,new):
    visits=changed=shared=positions=0
    old_abs=set();new_abs=set()
    for layer,rs in old["routes"].items():
        for t,r in rs.items():
            s=new["routes"][layer][t]
            assert r["bank_size"]==s["bank_size"]
            a,b=set(r["ids"]),set(s["ids"])
            assert len(a)==len(b)==min(2,r["bank_size"])
            assert min(a|b)>=0 and max(a|b)<r["bank_size"]
            start=max(0,t//64-8-32)
            old_abs.update((layer,start+j) for j in a)
            new_abs.update((layer,start+j) for j in b)
            visits+=min(2,r["bank_size"]);shared+=len(a&b); changed+=a!=b; positions+=1
    return {"selected_slots":visits,"changed_positions":changed,"positions":positions,
            "selected_slot_overlap":shared/visits,"original_distinct_block_layer":len(old_abs),
            "candidate_distinct_block_layer":len(new_abs),"is_evidence_coverage_for_QA":False}

def classify(y,yy,base,part,c):
    r=p.result(y,yy,base,part,c)
    for k in ("layer_deltas","hard_frontend_flip_times"):
        r.pop(k)
    return r

@torch.no_grad()
def timings(m,x):
    run={False:[],True:[]}
    for v in (False,True):
        with timed_policy(v):m(x,carry=True)
    for v in (False,True,True,False,False,True):
        with timed_policy(v):
            t=time.perf_counter()
            m(x,carry=True)
            run[v].append(time.perf_counter()-t)
    return {"original_samples_seconds":run[False],"optional_samples_seconds":run[True],
            "median_ratio":statistics.median(run[True])/statistics.median(run[False]),
            "scope":"CPU B1 prefill; untrained except engineering update; no tracing"}

def main():
    c=argparse.ArgumentParser()
    c.add_argument("--train",required=True);c.add_argument("--valid",required=True);c.add_argument("--out",required=True)
    c.add_argument("--threads",type=int,default=2)
    a=c.parse_args();torch.set_num_threads(a.threads)
    train,val=load(a.train,4096),load(a.valid,4096)
    if train[1]&val[1]: raise ValueError("overlapping docs")
    cpu=next((x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")),None)
    m=d.train_step("hybrid_assisted",train,4096)
    x,_=batch(val,random.Random(83),4096,1,torch.device("cpu"))
    y,base=d.panel(m,x,None)
    with hooks_with_policy():
        q,qbase=d.panel(m,x,None)
    res={"source":"unchanged assisted checkpoint / scores / prior formula; optional diagnostic policy only",
         "cpu":cpu,"threads":a.threads,"torch":str(torch.__version__),"python":platform.python_version(),
         "margin":MARGIN,"context":4096,"full_route_coverage":structural_coverage(base,qbase),
         "original_vs_option_full_logits":d.summary(y,q),
         "original_vs_option_full_argmax_changes":int(y.argmax(-1).ne(q.argmax(-1)).sum()),
         "rows":[]}
    for cut in CUTS:
        s,t=d.panel(m,x,cut)
        with hooks_with_policy():sq,tq=d.panel(m,x,cut)
        row={"cut":cut,"original":classify(y,s,base,t,cut),"option":classify(q,sq,qbase,tq,cut),
             "cross_policy_partition_coverage":structural_coverage(t,tq)}
        res["rows"].append(row)
    res["timings"]=timings(m,x)
    print(json.dumps(res,allow_nan=False),flush=True)
    Path(a.out).write_text(json.dumps(res,indent=2,allow_nan=False))

if __name__=="__main__":main()
