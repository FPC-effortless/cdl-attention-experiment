import os,json,hashlib
from concurrent.futures import ProcessPoolExecutor
import torch
import sweep as s
from bank import WindowBank
ROOT=s.ROOT
CONFIGS=[(width,gate) for width in (24,64) for gate in (False,True)]
def build(seed,i):
    width,gate=CONFIGS[i];return WindowBank(s.setup(seed,gate),width,seed)
def trained(job):
    stage,i,seed,steps=job
    saved=ROOT/"results"/f"bank-{stage}-{i}-{seed}.json"
    if saved.exists() and (stage=="short" or (ROOT/"weights"/f"bank-{i}-{seed}.pt").exists()):return json.loads(saved.read_text())
    m=build(seed,i)
    s.fit(m,seed,(1,1,1,CONFIGS[i][1]),steps)
    flags=s.assess(m,seed,False,False)
    if stage=="long":torch.save(m.state_dict(),ROOT/"weights"/f"bank-{i}-{seed}.pt")
    r=dict(recipe=i,seed=seed,steps=steps,scores=flags)
    (ROOT/"results"/f"bank-{stage}-{i}-{seed}.json").write_text(json.dumps(r,separators=(",",":")))
    return r
def audit(job):
    i,seed=job;m=build(seed,i);m.load_state_dict(torch.load(ROOT/"weights"/f"bank-{i}-{seed}.pt",weights_only=True));m.eval()
    with torch.inference_mode():
        x=torch.arange(13,94)[None,:];z=m(x);_,st=m(x[:,:46],carry=True);chunk=m(x[:,46:],state=st)
        error=(z[:,46:]-chunk).abs().max().item()
        assert error<.003
    out=dict(enabled=s.assess(m,seed,True,True),max_chunk_error=error)
    m.disabled=True;out["disabled"]=s.assess(m,seed,True,True)
    return out
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.old.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    with ProcessPoolExecutor(int(os.environ.get("BANK_WORKERS","4"))) as ex:a=list(ex.map(trained,[("short",i,seed,80) for i in range(4) for seed in s.SEEDS]))
    top=sorted(range(4),key=lambda i:s.rank(a,i),reverse=True)[:2]
    with ProcessPoolExecutor(int(os.environ.get("BANK_WORKERS","4"))) as ex:b=list(ex.map(trained,[("long",i,seed,384) for i in top for seed in s.SEEDS]))
    best=max(top,key=lambda i:s.rank(b,i))
    with ProcessPoolExecutor(3) as ex:c=list(ex.map(audit,[(best,seed) for seed in s.SEEDS]))
    (ROOT/"bank_audit.json").write_text(json.dumps(dict(configs=CONFIGS,top=top,best=best,results=dict(zip(s.SEEDS,c))),separators=(",",":")))
