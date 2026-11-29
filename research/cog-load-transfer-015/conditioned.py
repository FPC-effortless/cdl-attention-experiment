"""Condition all token coordinates of the recurrent branch with no task labels."""
import json,os
from concurrent.futures import ProcessPoolExecutor
import torch
from torch import nn
from torch.nn import functional as F
import sweep as s
import lag_search as ls
from lagbank import LagBank
CONDS=("rms","white","fresh")
def build(seed,i,branch_seed=None):
    initial=seed if branch_seed is None else branch_seed
    m=LagBank(s.setup(seed,False),64,initial)
    with torch.no_grad():
        E=m.native.parent.core.emb.weight.detach().clone()
        if CONDS[i]=="white":
            centered=E-E.mean(0);_,sing,v=torch.linalg.svd(centered,full_matrices=False)
            E=(centered@v.T)/(sing.clamp_min(.01))
        if CONDS[i]=="fresh":
            E=torch.randn(E.shape,generator=torch.Generator().manual_seed(initial+62015))
        E=F.normalize(E,dim=1)*E.shape[1]**.5
        m.token_table=nn.Embedding.from_pretrained(E,freeze=False)
        m.gain.fill_(.5)
    return m
def run(job):
    stage,seed,i,steps=job;ls.build=build;ls.CONFIGS=[(64,.0025)]*3
    return ls.train((stage,seed,i,steps),prefix="cond")
def audit(job):
    i,seed=job;m=build(seed,i);m.load_state_dict(torch.load(s.ROOT/"weights"/f"cond-{i}-{seed}.pt",weights_only=True));m.eval()
    with torch.inference_mode():
        x=torch.arange(13,94)[None,:];z=m(x);_,st=m(x[:,:46],carry=True);q=m(x[:,46:],state=st)
        err=(z[:,46:]-q).abs().max().item();assert err<.003
    out=dict(enabled=s.assess(m,seed,True,True),max_chunk_error=err)
    m.disabled=True;out["disabled"]=s.assess(m,seed,True,True);return out
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.old.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    with ProcessPoolExecutor(3) as ex:a=list(ex.map(run,[("short",seed,i,192) for i in range(3) for seed in s.SEEDS]))
    best=max(range(3),key=lambda i:s.rank(a,i))
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,[("long",seed,best,1024) for seed in s.SEEDS]))
    with ProcessPoolExecutor(3) as ex:r=list(ex.map(audit,[(best,seed) for seed in s.SEEDS]))
    (s.ROOT/"cond_audit.json").write_text(json.dumps(dict(configs=CONDS,best=best,results=dict(zip(s.SEEDS,r))),separators=(",",":")))
