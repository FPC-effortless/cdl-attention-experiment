"""Assisted CPU portability probe: strict gates, three cuts, one step per threading setting."""
import argparse,hashlib,json,platform,random
from pathlib import Path
import torch
from diagnose_streaming import train_step,panel,summary
from train import load,batch

CUTS=(575,2051,2625)

def margin(v):
    return {str(i):{"min":min(x["margin"] for x in layer.values() if x["margin"] is not None),
                   "within_1e_6":sum(x["margin"] is not None and x["margin"] <= 1e-6 for x in layer.values()),
                   "within_1e_5":sum(x["margin"] is not None and x["margin"] <= 1e-5 for x in layer.values())}
            for i,layer in v.items()}

def result(y, t, baseline, segment, c):
    metric=summary(y,t)
    metric["partition_after"]=c
    metric["strict_same_tolerance_pass"]=bool(torch.isclose(y.float(),t.float(),atol=5e-4,rtol=5e-5).all())
    metric["strict_tolerance_mismatched_logits"]=int((~torch.isclose(y.float(),t.float(),atol=5e-4,rtol=5e-5)).sum())
    metric["argmax_mismatches"]=int(y.argmax(-1).ne(t.argmax(-1)).sum())
    metric["hard_frontend_flip_times"]=[
        baseline["frontend"][0,:,k].ne(segment["frontend"][0,:,k]).nonzero().flatten().tolist() for k in (0,1)]
    metric["layer_deltas"]={str(i):summary(h,segment["blocks"][i]) for i,h in baseline["blocks"].items()}
    metric["membership_delta"]=[]
    metric["route_order_changes"]=0
    for i, rs in baseline["routes"].items():
        ss=segment["routes"][i]
        assert set(rs)==set(ss)
        for pos,r in rs.items():
            s=ss[pos]
            assert r["bank_size"]==s["bank_size"]
            if sorted(r["ids"])!=sorted(s["ids"]):
                metric["membership_delta"].append({"layer":i,"token":pos,"full":r,"split":s})
            if r["ids"]!=s["ids"]:
                metric["route_order_changes"]+=1
    return metric

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",required=True);p.add_argument("--valid",required=True);p.add_argument("--out",required=True)
    p.add_argument("--threads",type=int,choices=(1,2),required=True)
    a=p.parse_args();torch.set_num_threads(a.threads)
    corpus=load(a.train,4096);valid=load(a.valid,4096)
    if corpus[1]&valid[1]:raise ValueError("document overlap")
    try:
        cpu=next(x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name"))
    except (OSError,StopIteration):
        cpu=None
    m=train_step("hybrid_assisted",corpus,4096)
    x,_=batch(valid,random.Random(83),4096,1,torch.device("cpu"))
    y,base=panel(m,x,None)
    results={"model":"hybrid_assisted","context":4096,"batch":1,"dtype":"float32","threads":torch.get_num_threads(),
        "torch":str(torch.__version__),"cpu_model":cpu,"python":platform.python_version(),
        "validation_window_sha":hashlib.sha256(bytes(x[0].tolist())).hexdigest(),"baseline_route_margins":margin(base["routes"]),
        "tolerance":{"atol":.0005,"rtol":.00005},"scope":"one-update engineering portability, not model quality",
        "rows":[]}
    for cut in CUTS:
        yy,ss=panel(m,x,cut)
        r=result(y,yy,base,ss,cut)
        if r["membership_delta"] and not r["strict_same_tolerance_pass"]:
            ff,_=panel(m,x,cut,base["routes"])
            r["route_forced_diagnostic_only"]=summary(y,ff)|{"same_tolerance_would_pass":
                                bool(torch.isclose(y.float(),ff.float(),atol=.0005,rtol=.00005).all())}
        results["rows"].append(r);print(json.dumps({"threads":a.threads,"cpu":cpu,"case":r},allow_nan=False),flush=True)
        Path(a.out).write_text(json.dumps(results,indent=2,allow_nan=False))
    if not all(q["strict_same_tolerance_pass"] for q in results["rows"]):
        raise SystemExit("one or more partition cuts failed the original tolerance")

if __name__=="__main__":main()
