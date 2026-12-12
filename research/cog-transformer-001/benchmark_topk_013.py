"""Same host, same weights and real documents: isolate retrieval budget cost.
One real LM update is engineering initialization, not trained quality.
"""
import argparse,hashlib,json,random,statistics,time
from pathlib import Path
import torch
from torch.nn.functional import cross_entropy
from model import build,state_bytes,GQA
from train import load,batch
from decode_candidates import native_install,restore

def main():
    p=argparse.ArgumentParser();p.add_argument("--train",required=True);p.add_argument("--valid",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    torch.set_num_threads(2)
    train,valid=load(a.train,4096),load(a.valid,4096)
    if train[1]&valid[1]:raise ValueError("split overlap")
    x,y=batch(train,random.Random(17),4096,1,torch.device("cpu"))
    m=build("hybrid_assisted",seed=17);opt=torch.optim.AdamW(m.parameters(),lr=3e-4,foreach=False,fused=False)
    cross_entropy(m(x).flatten(0,1),y.flatten()).backward();opt.step();m.eval()
    cpu=next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name"))
    report={"scope":"same one-update model weights; engineering cost of k, not trained binding quality","cpu":cpu,"threads":2,"rows":[]}
    rng=random.Random(1313)
    with torch.inference_mode():
        for length in (8192,32768):
            eligible=[d for d in valid[0] if len(d)>=length+32]
            if not eligible:raise RuntimeError("missing real document")
            for doc in rng.sample(eligible,min(3,len(eligible))):
                raw=doc[:length+32];z=torch.tensor(list(raw),dtype=torch.long)[None]
                modes=[2,4,8,16]
                samples={k:[] for k in modes}
                # Warm each variant once; real prefill uses identical 512-byte chunks.
                for repeat in range(4):
                    rng.shuffle(modes)
                    for k in modes:
                        for block in m.blocks:
                            if isinstance(block,GQA) and block.mode=="assisted":block.topk=k
                        s=None;t0=time.perf_counter()
                        for start in range(0,length,512):out,s=m(z[:,start:min(start+512,length)],s,True)
                        prefill=time.perf_counter()-t0
                        old=native_install(m)
                        try:
                            t0=time.perf_counter()
                            for i in range(length,length+32):out,s=m(z[:,i:i+1],s,True)
                            decode=time.perf_counter()-t0
                        finally:restore(old)
                        if not torch.isfinite(out).all():raise RuntimeError("nonfinite output")
                        state=state_bytes(s)
                        if repeat:samples[k].append({"prefill_seconds":prefill,"decode_seconds":decode,"state_bytes":state})
                        del s,out
                for k,vals in sorted(samples.items()):
                    row={"context":length,"input_sha256":hashlib.sha256(raw).hexdigest(),"topk":k,"prefill_bps":length/statistics.median(v["prefill_seconds"] for v in vals),"decode_bps":32/statistics.median(v["decode_seconds"] for v in vals),"state_bytes":vals[0]["state_bytes"],"raw_repeats":vals}
                    if any(v["state_bytes"]!=row["state_bytes"] for v in vals):raise RuntimeError("state size instability")
                    report["rows"].append(row);print(json.dumps(row),flush=True)
                if len({v[0]["state_bytes"] for v in samples.values()})!=1:raise RuntimeError("retrieval budget changed persistent state")
                Path(a.out).write_text(json.dumps(report,indent=2))
if __name__=="__main__":main()
