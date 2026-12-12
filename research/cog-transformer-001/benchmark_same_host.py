"""Same-host repeated inference comparison, one real training update per model."""
import argparse, hashlib, json, platform, random, statistics, time
from pathlib import Path
import torch
from torch.nn import functional as F
from model import build, count, state_bytes
from train import load,batch

def main():
    p=argparse.ArgumentParser();p.add_argument("--train",required=True);p.add_argument("--valid",required=True);p.add_argument("--out",required=True)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--lengths",type=int,nargs="+",default=[512,4096,8192]);p.add_argument("--decode",type=int,default=32)
    a=p.parse_args();torch.set_num_threads(a.threads)
    train,valid=load(a.train,4096),load(a.valid,4096)
    if train[1]&valid[1]:raise ValueError("split overlap")
    x,y=batch(train,random.Random(17),4096,1,torch.device("cpu"))
    modes=("gqa","hybrid_local","hybrid_assisted","hybrid_fifo","gqa_frontend","native")
    models={}
    for mode in modes:
        m=build(mode,seed=17);opt=torch.optim.AdamW(m.parameters(),lr=3e-4,foreach=False,fused=False)
        loss=F.cross_entropy(m(x).flatten(0,1),y.flatten());loss.backward();opt.step()
        models[mode]=m.eval()
    cpu=next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),None)
    result={"scope":"one-real-update weights; matched CPU inference, not trained quality","cpu":cpu,"threads":a.threads,"torch":str(torch.__version__),"python":platform.python_version(),"params":{k:count(v) for k,v in models.items()},"rows":[]}
    rng=random.Random(404)
    with torch.inference_mode():
        for length in a.lengths:
            eligible=[d for d in valid[0] if len(d)>=length+a.decode]
            if not eligible:raise ValueError("no eligible validation text")
            doc=rng.choice(eligible);offset=rng.randrange(len(doc)-length-a.decode+1)
            raw=doc[offset:offset+length+a.decode];z=torch.tensor(list(raw),dtype=torch.long)[None]
            timings={mode:[] for mode in modes}
            for repeat in range(a.repeats+1):
                order=list(modes);rng.shuffle(order)
                for mode in order:
                    m=models[mode]
                    t=time.perf_counter();_,s=m(z[:,:length],carry=True);prefill=time.perf_counter()-t
                    size=state_bytes(s);t=time.perf_counter()
                    for i in range(length,length+a.decode):_,s=m(z[:,i:i+1],s,True)
                    decode=time.perf_counter()-t
                    if repeat:timings[mode].append({"prefill_seconds":prefill,"decode_seconds":decode,"state_bytes":size})
            for mode,records in timings.items():
                row={"mode":mode,"context":length,"input_sha256":hashlib.sha256(raw).hexdigest(),"prefill_bytes_s":length/statistics.median(r["prefill_seconds"] for r in records),"decode_bytes_s":a.decode/statistics.median(r["decode_seconds"] for r in records),"state_bytes":records[0]["state_bytes"],"raw_repeats":records}
                result["rows"].append(row);print(json.dumps(row),flush=True)
            Path(a.out).write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
