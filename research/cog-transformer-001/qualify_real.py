"""Real-document GPU/CPU qualification. Not a language-quality fit."""
import argparse, io, json, random, time
from pathlib import Path
import torch
from torch.nn import functional as F
from model import build, count, state_bytes, MODES
from train import load,batch,sync

def run(mode,train,valid,a,device):
    m=build(mode,seed=a.seed).to(device);opt=torch.optim.AdamW(m.parameters(),lr=3e-4,foreach=False,fused=False)
    x,y=batch(train,random.Random(a.seed),a.context,1,device)
    m.train();sync(device);start=time.perf_counter()
    with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=a.precision=="bf16"):
        z=m(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten())
    if not torch.isfinite(loss):raise RuntimeError("nonfinite loss")
    loss.backward()
    grads={n:p.grad for n,p in m.named_parameters()}
    missing=[n for n,g in grads.items() if g is None]
    nonfinite=[n for n,g in grads.items() if g is not None and not torch.isfinite(g).all()]
    if missing or nonfinite:
        raise RuntimeError(f"{mode}: missing gradient {missing}; nonfinite gradient {nonfinite}")
    router_norm=sum(g.float().abs().sum().item() for n,g in grads.items() if n.endswith("gate.weight"))
    if mode in ("hybrid_assisted","hybrid_assisted_hard") and not router_norm>0:raise RuntimeError("no router gradient")
    opt.step();sync(device);step_s=time.perf_counter()-start
    del z,grads
    vx,_=batch(valid,random.Random(83),a.context,1,device)
    m.eval()
    with torch.no_grad(),torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=a.precision=="bf16"):
        sync(device);start=time.perf_counter();full,fs=m(vx,carry=True);sync(device);prefill_s=time.perf_counter()-start
        cut=a.context//2+3
        left,ls=m(vx[:,:cut],carry=True)
        buf=io.BytesIO();torch.save(ls,buf);buf.seek(0)
        restored=torch.load(buf,weights_only=True,map_location=device)
        right,rs=m(vx[:,cut:],restored,True)
        streaming=torch.cat((left,right),1)
        diff=(full.float()-streaming.float()).abs().max().item()
        agree=full.argmax(-1).eq(streaming.argmax(-1)).float().mean().item()
        atol,rtol=(.15,.03) if a.precision=="bf16" else (5e-4,5e-5)
        torch.testing.assert_close(full.float(),streaming.float(),atol=atol,rtol=rtol)
        _,s=m(vx[:,:-a.decode],carry=True)
        sync(device);start=time.perf_counter()
        for i in range(a.context-a.decode,a.context): _,s=m(vx[:,i:i+1],s,True)
        sync(device);decode_s=time.perf_counter()-start
    return {"mode":mode,"params":count(m),"one_update_loss":loss.item(),"update_s":step_s,"prefill_bytes_s":a.context/prefill_s,"decode_bytes_s":a.decode/decode_s,"state_bytes":state_bytes(fs),"streaming_max_abs":diff,"prediction_agreement":agree,"router_gradient_l1":router_norm}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--train",required=True);p.add_argument("--valid",required=True);p.add_argument("--out",required=True)
    p.add_argument("--seed",type=int,default=17);p.add_argument("--device",default="cuda");p.add_argument("--precision",choices=["fp32","bf16"],default="fp32");p.add_argument("--context",type=int,default=4096);p.add_argument("--decode",type=int,default=16);p.add_argument("--modes",nargs="+",choices=MODES,default=MODES);a=p.parse_args()
    if a.context<=2624 or not 0<a.decode<a.context//2:raise ValueError("require archive eviction and valid decode")
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    if device.type=="cuda":torch.backends.cuda.matmul.allow_tf32=False
    train,valid=load(a.train,a.context),load(a.valid,a.context)
    if train[1]&valid[1]:raise ValueError("train/validation overlap")
    rows=[]
    failed=[]
    for mode in a.modes:
        try:
            row={"status":"passed",**run(mode,train,valid,a,device)}
        except (AssertionError,RuntimeError,ValueError) as exc:
            # Preserve independent arm receipts even when another arm fails.
            # The full command still exits nonzero below on any failed arm.
            row={"mode":mode,"status":"failed","error_type":type(exc).__name__,"error":str(exc)}
            failed.append(mode)
        rows.append(row);print(json.dumps(row),flush=True)
        Path(a.out).write_text(json.dumps({"device":str(device),"precision":a.precision,"torch":str(torch.__version__),"context":a.context,"rows":rows,"failed_modes":failed,"expected_modes":a.modes,"scope":"one-update engineering check, not model-quality experiment"},indent=2))
    if failed:
        raise SystemExit("real-document qualification failed: "+", ".join(failed))
