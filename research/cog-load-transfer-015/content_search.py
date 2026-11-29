import os,json
from concurrent.futures import ProcessPoolExecutor
import torch
import sweep as s
from content import ContentCOG
CONFIGS=[(w,t) for w in (32,64) for t in (False,True)]
def model(seed,i):
    w,t=CONFIGS[i];return ContentCOG(s.setup(seed,False),w,seed,t)
def train(job):
    stage,seed,i,steps=job;m=model(seed,i);s.fit(m,seed,(1,1,1,False),steps)
    r=dict(seed=seed,recipe=i,steps=steps,scores=s.assess(m,seed,False,False))
    (s.ROOT/"results"/f"content-{stage}-{i}-{seed}.json").write_text(json.dumps(r))
    if stage=="long":torch.save(m.state_dict(),s.ROOT/"weights"/f"content-{i}-{seed}.pt")
    return r
def audit(job):
    seed,i=job;m=model(seed,i);m.load_state_dict(torch.load(s.ROOT/"weights"/f"content-{i}-{seed}.pt",weights_only=True));m.eval()
    with torch.inference_mode():
        x=torch.arange(13,94)[None,:];z=m(x);_,st=m(x[:,:46],carry=True);chunk=m(x[:,46:],state=st)
        err=(z[:,46:]-chunk).abs().max().item()
        assert err<.003
    out=dict(enabled=s.assess(m,seed,True,True),max_chunk_error=err);m.disabled=True
    out["disabled"]=s.assess(m,seed,True,True)
    return out
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.old.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    with ProcessPoolExecutor(4) as ex:short=list(ex.map(train,[("short",seed,i,96) for i in range(4) for seed in s.SEEDS]))
    top=sorted(range(4),key=lambda i:s.rank(short,i),reverse=True)[:2]
    with ProcessPoolExecutor(4) as ex:long=list(ex.map(train,[("long",seed,i,448) for i in top for seed in s.SEEDS]))
    best=max(top,key=lambda i:s.rank(long,i))
    with ProcessPoolExecutor(3) as ex:r=list(ex.map(audit,[(seed,best) for seed in s.SEEDS]))
    (s.ROOT/"content_audit.json").write_text(json.dumps(dict(configs=CONFIGS,top=top,best=best,results=dict(zip(s.SEEDS,r))),separators=(",",":")))
