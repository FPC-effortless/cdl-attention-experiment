import torch
from diagnostics import world,LENGTHS,ids,suffix_logp,retrieval,suppress,resource
from model import build
torch.set_num_threads(2)
m=build('1.7m').eval()
for mode in ('binding','revision'):
 for length in LENGTHS:
  p,opts,old=world(0,length,mode);assert len(p[0])==len(p[1])==length and p[0]!=p[1] and opts[0]!=opts[1]
with torch.inference_mode():
 p,opts,_=world(0,256,'binding');scores=suffix_logp(m,p[0],opts,chunk=64);x=ids(p[0]+opts[0]);z=m(x);ref=z[:,255:-1].log_softmax(-1).gather(-1,ids(opts[0])[...,None]).sum().item();assert abs(ref-scores[0])<1e-4
 r=retrieval(m,256,2,'revision');assert len(r['records'])==2
 for kind in ('native_read','unified_side','attention_mix'):
  with suppress(m,kind) as n:assert n>0;y=suffix_logp(m,p[0],opts)
  z=suffix_logp(m,p[0],opts);assert max(abs(a-b) for a,b in zip(z,scores))<1e-4
 print('engineering-only suffix scoring and reversible intervention checks passed')
