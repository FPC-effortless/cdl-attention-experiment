"""Do corpus-only lexical features improve unseen-source transfer at fixed training?"""
import os,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
import sweep as s
import conditioned as c
import lag_search as ls
EXTRA=(("Right","Wrong"),("Exact","Rumor"),("Backed","Rumour"),("Trusted","Dubious"),("Correct","Inexact"),("Verified","Spurious"),("Accurate","Imagined"),("Evidence","Nonsense"),("Attested","Baseless"),("Approved","Invented"),("Confirmed","Unfounded"))
assert all(len(a)==len(b) for a,b in EXTRA)
def build(seed,i):
    m=c.build(seed,1);z=torch.from_numpy(np.load(s.ROOT/"word_vectors.npy"))
    if i==0:z=z[torch.randperm(len(z),generator=torch.Generator().manual_seed(6215))]
    m.lex_table=nn.Embedding.from_pretrained(z,freeze=True)
    m.lex_context=nn.Conv1d(32,48,22,bias=False)
    return m
def train(job):
    i,seed=job;ls.CONFIGS=[(64,.0025)]*2;ls.build=build
    s.TRAIN_WORDS=tuple(dict.fromkeys(s.TRAIN_WORDS+EXTRA))
    return ls.train(("long",seed,i,896),prefix="lex")
def audit(job):
    i,seed=job;m=build(seed,i);m.load_state_dict(torch.load(s.ROOT/"weights"/f"lex-{i}-{seed}.pt",weights_only=True));m.eval()
    with torch.inference_mode():
        x=torch.arange(13,94)[None,:];z=m(x);_,st=m(x[:,:46],carry=True);q=m(x[:,46:],state=st)
        err=(z[:,46:]-q).abs().max().item();assert err<.003
    out=dict(enabled=s.assess(m,seed,True,True),max_chunk_error=err);m.disabled=True
    out["disabled"]=s.assess(m,seed,True,True);return out
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.old.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    jobs=[(i,seed) for i in range(2) for seed in s.SEEDS]
    with ProcessPoolExecutor(3) as ex:a=list(ex.map(train,jobs))
    with ProcessPoolExecutor(3) as ex:r=list(ex.map(audit,jobs))
    (s.ROOT/"lex_audit.json").write_text(json.dumps(dict(configs=["row permutation","corpus"],best=1,results=dict(zip(s.SEEDS,r[3:])),permuted=dict(zip(s.SEEDS,r[:3]))),separators=(",",":")))
