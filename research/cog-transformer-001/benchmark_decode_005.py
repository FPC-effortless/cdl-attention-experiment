"""Same-weight real-input decode comparisons with explicit numerical gate."""
import argparse,json,random,statistics,time,hashlib
from pathlib import Path
import torch
from torch.nn.functional import cross_entropy
from model import build,state_bytes
from train import load,batch
from decode_candidates import native_install,restore,preallocated_install

def main():
    p=argparse.ArgumentParser();p.add_argument("--train",required=True);p.add_argument("--valid",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();torch.set_num_threads(2)
    train,valid=load(a.train,4096),load(a.valid,4096)
    if train[1]&valid[1]:raise ValueError("split overlap")
    x,y=batch(train,random.Random(17),4096,1,torch.device("cpu"))
    modes=("gqa","hybrid_local","hybrid_assisted","native")
    models={}
    for mode in modes:
        m=build(mode,seed=17);opt=torch.optim.AdamW(m.parameters(),lr=3e-4,foreach=False,fused=False)
        cross_entropy(m(x).flatten(0,1),y.flatten()).backward();opt.step()
        models[mode]=m.eval()
    cpu=next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),None)
    report={"cpu":cpu,"threads":2,"scope":"one real update; reference vs isolated inference candidates; cache initialization timed separately","rows":[]}
    rng=random.Random(505)
    with torch.inference_mode():
        for length in (512,8192,16384,32768):
            eligible=[d for d in valid[0] if len(d)>=length+32]
            if not eligible:
                report["rows"].append({"context":length,"status":"no eligible real document"});continue
            raw=rng.choice(eligible)[:length+32];z=torch.tensor(list(raw),dtype=torch.long)[None]
            for mode,m in models.items():
                _,initial=m(z[:,:length],carry=True)
                def run(fast):
                    s=initial;old=[];setup=0.
                    try:
                        if fast:
                            t=time.perf_counter()
                            if mode=="gqa":
                                layers,last,old=preallocated_install(m,s,32);s=(layers,last)
                            else:old=native_install(m)
                            setup=time.perf_counter()-t
                        outputs=[];start=time.perf_counter()
                        for i in range(length,length+32):
                            out,s=m(z[:,i:i+1],s,True);outputs.append(out)
                        elapsed=time.perf_counter()-start
                        return torch.cat(outputs,1),elapsed,setup,state_bytes(s)
                    finally:restore(old)
                baseline=run(False);candidate=run(True)
                torch.testing.assert_close(baseline[0],candidate[0],atol=5e-4,rtol=5e-5)
                mismatch=int(baseline[0].argmax(-1).ne(candidate[0].argmax(-1)).sum())
                if mismatch:raise ValueError("argmax mismatch")
                samples={False:[],True:[]}
                for rep in range(3):
                    order=[False,True];rng.shuffle(order)
                    for fast in order:
                        out,sec,setup,size=run(fast)
                        torch.testing.assert_close(baseline[0],out,atol=5e-4,rtol=5e-5)
                        samples[fast].append((sec,setup,size))
                row={"mode":mode,"context":length,"input_sha256":hashlib.sha256(raw).hexdigest(),"baseline_decode_bps":32/statistics.median(x[0] for x in samples[False]),"candidate_decode_bps":32/statistics.median(x[0] for x in samples[True]),"candidate_setup_seconds":statistics.median(x[1] for x in samples[True]),"baseline_end_state_bytes":samples[False][0][2],"candidate_end_state_bytes":samples[True][0][2],"max_logit_delta":float((baseline[0]-candidate[0]).abs().max()),"prediction_mismatches":mismatch,"raw_repeats":{str(k):v for k,v in samples.items()}}
                report["rows"].append(row);print(json.dumps(row),flush=True)
                Path(a.out).write_text(json.dumps(report,indent=2))
if __name__=="__main__":main()
