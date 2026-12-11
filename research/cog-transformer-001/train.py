"""Real-document byte-LM training; fixed target exposure, split isolation.
Example: python train.py --train train.jsonl --valid valid.jsonl --mode hybrid_assisted --out runs/assisted
JSONL records require text, and must be document-level rather than concatenated splits.
"""
import argparse, bisect, hashlib, json, math, random, time
from pathlib import Path
import torch
from torch.nn import functional as F
from model import build, count, state_bytes, MODES

def load(path,context):
    docs=[]; ids=set(); offsets=[]; total=0
    with open(path,"rb") as f:
        for line in f:
            text=json.loads(line)["text"].encode("utf-8")
            h=hashlib.sha256(text).hexdigest()
            if h in ids: continue
            ids.add(h)
            if len(text)<=context: continue
            docs.append(text)
            total+=len(text)-context
            offsets.append(total)
    if not total: raise ValueError("no eligible documents")
    return docs,ids,offsets

def batch(corpus,rng,context,b,device):
    docs,_,ends=corpus
    rows=[]
    for _ in range(b):
        j=rng.randrange(ends[-1]); i=bisect.bisect_right(ends,j)
        start=j-(ends[i-1] if i else 0)
        rows.append(list(docs[i][start:start+context+1]))
    z=torch.tensor(rows,dtype=torch.long,device=device)
    return z[:,:-1],z[:,1:]

def sync(device):
    if device.type=="cuda": torch.cuda.synchronize(device)

@torch.no_grad()
def evaluate(model,corpus,args,device):
    model.eval();rng=random.Random(20261211);loss=0.;correct=0
    for _ in range(args.eval_batches):
        x,y=batch(corpus,rng,args.context,args.batch,device)
        z=model(x)
        loss+=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction="sum").item()
        correct+=z.argmax(-1).eq(y).sum().item()
    n=args.eval_batches*args.batch*args.context
    model.train()
    return {"bpb":loss/n/math.log(2),"byte_accuracy":correct/n,"evaluated_bytes":n}

@torch.no_grad()
def profile(model,corpus,args,device):
    model.eval();results=[]
    for length in args.profile_lengths:
        eligible=[d for d in corpus[0] if len(d)>=length+args.decode]
        if not eligible:
            results.append({"context":length,"status":"no eligible validation document"});continue
        x=torch.tensor(list(eligible[0][:length+args.decode]),device=device,dtype=torch.long)[None]
        for _ in range(2):
            _,s=model(x[:,:length],carry=True)
            _,s=model(x[:,length:length+1],s,True)
        pre=[];dec=[];sizes=[]
        for _ in range(3):
            if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
            sync(device);t=time.perf_counter()
            _,s=model(x[:,:length],carry=True)
            sync(device);pre.append(time.perf_counter()-t);sizes.append(state_bytes(s))
            sync(device);t=time.perf_counter()
            for i in range(length,length+args.decode): _,s=model(x[:,i:i+1],s,True)
            sync(device);dec.append(time.perf_counter()-t)
        results.append({"context":length,"prefill_bytes_per_s":length/sorted(pre)[1],"teacher_forced_decode_bytes_per_s":args.decode/sorted(dec)[1],"prefill_state_bytes":sizes[1],"end_state_bytes":state_bytes(s),"cuda_peak_allocated_bytes_last_repeat":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None})
    return results

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--train",required=True);p.add_argument("--valid",required=True)
    p.add_argument("--mode",choices=MODES,required=True);p.add_argument("--out",required=True)
    p.add_argument("--seed",type=int,default=17);p.add_argument("--context",type=int,default=2048)
    p.add_argument("--batch",type=int,default=4);p.add_argument("--target-bytes",type=int,default=100_000_000)
    p.add_argument("--eval-batches",type=int,default=32);p.add_argument("--eval-every",type=int,default=250)
    p.add_argument("--lr",type=float,default=3e-4);p.add_argument("--device",default="cuda")
    p.add_argument("--precision",choices=("fp32","bf16"),default="fp32")
    p.add_argument("--profile-lengths",type=int,nargs="+",default=[512,2048,4096,8192,32768])
    p.add_argument("--decode",type=int,default=32)
    p.add_argument("--time-budget",type=float,default=None,help="optional active training seconds cap")
    a=p.parse_args()
    if min(a.context,a.batch,a.target_bytes,a.eval_batches,a.eval_every,a.decode,*a.profile_lengths)<1: p.error("positive values required")
    device=torch.device(a.device)
    if device.type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable")
    torch.manual_seed(a.seed)
    if device.type=="cuda": torch.backends.cuda.matmul.allow_tf32=False
    train,valid=load(a.train,a.context),load(a.valid,a.context)
    if train[1]&valid[1]: raise ValueError("exact document overlap between splits")
    rng=random.Random(a.seed)
    m=build(a.mode,seed=a.seed).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=.1,foreach=False,fused=False)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    config=vars(a)|{"model_config":vars(m.cfg),"params":count(m),"torch":torch.__version__,"hardware":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU","train_sha256":hashlib.file_digest(open(a.train,"rb"),"sha256").hexdigest(),"valid_sha256":hashlib.file_digest(open(a.valid,"rb"),"sha256").hexdigest(),"train_documents":len(train[0]),"valid_documents":len(valid[0])}
    (out/"config.json").write_text(json.dumps(config,indent=2))
    seen=step=0;elapsed=0.
    with (out/"metrics.jsonl").open("w") as f:
        while seen<a.target_bytes and (a.time_budget is None or elapsed<a.time_budget):
            x,y=batch(train,rng,a.context,a.batch,device)
            sync(device);t=time.perf_counter();opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=a.precision=="bf16"):
                z=m(x);loss=F.cross_entropy(z.flatten(0,1),y.flatten())
            if not torch.isfinite(loss): raise RuntimeError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
            sync(device);elapsed+=time.perf_counter()-t
            seen+=x.numel();step+=1
            if step%a.eval_every==0 or seen>=a.target_bytes or (a.time_budget is not None and elapsed>=a.time_budget):
                row={"step":step,"target_bytes":seen,"training_seconds":elapsed,"train_bpb":loss.item()/math.log(2),"training_bytes_per_s":seen/elapsed}|evaluate(m,valid,a,device)
                print(json.dumps(row),flush=True);f.write(json.dumps(row)+"\n");f.flush()
                torch.save({"model":m.state_dict(),"optimizer":opt.state_dict(),"rng":rng.getstate(),"torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else None,"config":config,"step":step,"seen":seen},out/"checkpoint.pt")
    (out/"profile.json").write_text(json.dumps(profile(m,valid,a,device),indent=2))

if __name__=="__main__": main()
