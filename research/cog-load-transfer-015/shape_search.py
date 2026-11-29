"""Prevent spelling-specific raw write gates; preserve byte-specific value/address paths."""
import os,json
from concurrent.futures import ProcessPoolExecutor
import torch
from torch import nn
import sweep as s
import lex_search as lex
import lag_search as ls
def build(seed,i):
    m=lex.build(seed,i)
    p=s.ROOT/"weights"/f"lex-{i}-{seed}.pt";m.load_state_dict(torch.load(p,weights_only=True))
    e=m.token_table.weight.detach();allids=torch.arange(len(e))
    kinds=torch.zeros_like(allids)
    for j,lo,hi in ((1,65,90),(2,97,122),(3,48,57)):
        kinds[(allids>=lo)&(allids<=hi)]=j
    m.shape_table=nn.Embedding.from_pretrained(torch.stack([e[kinds==j].mean(0) for j in range(4)]),freeze=False)
    return m
def train(job):
    i,seed=job;ls.CONFIGS=[(64,.001)]*2;ls.build=build
    s.TRAIN_WORDS=tuple(dict.fromkeys(s.TRAIN_WORDS+lex.EXTRA))
    return ls.train(("long",seed,i,384),prefix="shape")
def audit(job):
    i,seed=job;m=build(seed,i);m.load_state_dict(torch.load(s.ROOT/"weights"/f"shape-{i}-{seed}.pt",weights_only=True));m.eval()
    with torch.inference_mode():
        x=torch.arange(13,94)[None,:];z=m(x);_,st=m(x[:,:46],carry=True);q=m(x[:,46:],state=st)
        err=(z[:,46:]-q).abs().max().item();assert err<.003
    out=dict(enabled=s.assess(m,seed,True,True),max_chunk_error=err);m.disabled=True
    out["disabled"]=s.assess(m,seed,True,True);return out
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.old.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    jobs=[(i,seed) for i in range(2) for seed in s.SEEDS]
    with ProcessPoolExecutor(4) as ex:list(ex.map(train,jobs))
    with ProcessPoolExecutor(3) as ex:r=list(ex.map(audit,jobs))
    (s.ROOT/"shape_audit.json").write_text(json.dumps(dict(configs=["permuted","corpus"],best=1,results=dict(zip(s.SEEDS,r[3:])),permuted=dict(zip(s.SEEDS,r[:3]))),separators=(",",":")))
