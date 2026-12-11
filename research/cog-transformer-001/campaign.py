"""Run all seven arms, three seeds, with explicit GPU gate and resumable outputs."""
import argparse, json, subprocess, sys
from pathlib import Path
import torch
from model import MODES

HERE=Path(__file__).resolve().parent
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",required=True);p.add_argument("--out",required=True)
    p.add_argument("--target-bytes",type=int,default=100_000_000);p.add_argument("--context",type=int,default=4096)
    p.add_argument("--batch",type=int,default=2);p.add_argument("--seeds",type=int,nargs="+",default=[17,29,43])
    p.add_argument("--modes",nargs="+",choices=MODES,default=MODES);p.add_argument("--precision",choices=["fp32","bf16"],default="fp32")
    p.add_argument("--time-budget",type=float);p.add_argument("--skip-preflight",action="store_true")
    a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError("GPU campaign requires CUDA")
    if a.precision=="bf16" and not torch.cuda.is_bf16_supported():raise RuntimeError("GPU does not support BF16")
    data=Path(a.data).resolve();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    base=["--train",str(data/"train.jsonl"),"--valid",str(data/"validation.jsonl"),"--context",str(a.context),"--device","cuda","--precision",a.precision]
    if not a.skip_preflight:
        subprocess.run([sys.executable,str(HERE/"qualify_real.py"),*base,"--out",str(out/"gpu-preflight.json"),"--modes",*a.modes],check=True)
    for seed in a.seeds:
        for mode in a.modes:
            name=f"{mode}-{seed}";run=out/name
            cmd=[sys.executable,str(HERE/"train.py"),*base,"--out",str(run),"--mode",mode,"--seed",str(seed),"--batch",str(a.batch),"--target-bytes",str(a.target_bytes)]
            if a.time_budget is not None:cmd+=["--time-budget",str(a.time_budget)]
            # Completed runs also invoke strict resume: verifies source/data/config, then profiles.
            if (run/"checkpoint.pt").exists():cmd+=["--resume"]
            elif run.exists():raise RuntimeError(f"incomplete run without checkpoint: {run}; preserve and move it before restart")
            subprocess.run(cmd,check=True)
            print(json.dumps({"arm":mode,"seed":seed,"status":"completed","output":str(run)}),flush=True)
