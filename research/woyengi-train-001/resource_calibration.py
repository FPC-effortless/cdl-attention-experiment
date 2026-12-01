"""Measured full-context CPU resource calibration, not a scientific training run."""
import argparse,json,os,platform,time,statistics,resource
from pathlib import Path
import torch
from torch.nn import functional as F
from models import ARMS,build,logits,parameters
from corpus import read,write,sha

def measure(recipe_path,arm,threads=4,microbatch=4):
    r=read(recipe_path);cfg=r["recipe"]["calibration"];t=cfg["context"];b=cfg["global_sequences_per_update"]
    if b%microbatch:raise ValueError("invalid microbatch")
    torch.set_num_threads(threads);torch.use_deterministic_algorithms(True)
    m=build(arm,9001,t);opt=torch.optim.AdamW([{"params":[p for p in m.parameters() if p.ndim>=2],"weight_decay":.1},{"params":[p for p in m.parameters() if p.ndim<2],"weight_decay":0.}],lr=0.0006,betas=(.9,.95),eps=1e-8)
    g=torch.Generator().manual_seed(29);data=torch.randint(0,256,(b,t+1),generator=g)
    def step():
        opt.zero_grad(set_to_none=True)
        for x in data.split(microbatch):
            loss=F.cross_entropy(logits(m,x[:,:-1]).flatten(0,1),x[:,1:].flatten())*(len(x)/b)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    step();times=[]
    for i in range(5):
        a=time.perf_counter();step();times.append(time.perf_counter()-a)
    sec=statistics.median(times)
    return {"status":"RESOURCE_CALIBRATION_ONLY","arm":arm,"parameters":parameters(m),"context":t,"global_batch":b,"microbatch":microbatch,"threads":threads,
        "precision":"FP32","hardware":next((x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")),platform.processor()),
        "torch":str(torch.__version__),"recipe_sha256":sha(recipe_path),"warmup_updates":1,"timed_updates":5,"update_seconds":times,"median_seconds":sec,
        "target_bytes_per_second":t*b/sec,"projected_fit_hours_excluding_eval_checkpoint_io":sec*cfg["updates"]/3600,
        "process_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "scientific_training_updates":0,"synthetic_inputs":True}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--recipe",required=True);p.add_argument("--arm",choices=ARMS,required=True);p.add_argument("--out",required=True);a=p.parse_args()
    result=measure(a.recipe,a.arm);write(a.out,result);print(json.dumps(result),flush=True)
