import json,torch
from pixel_v2 import match_parameters,caption_ids
from torch.nn import functional as F
torch.set_num_threads(1);torch.manual_seed(234);r=[]
for arm,v in [(a,'mean_factor') for a in ['HHconv','UAconv','A0','GRU']]+[('HHconv','mean_flat')]:
 m,ff,n=match_parameters(arm,colors=19,variant=v);m.eval();c=torch.tensor([caption_ids('red sword, medium, center middle, shaded',48),caption_ids('blue sword, medium, center middle, shaded',48)]);x=torch.randint(0,19,(2,32));x[:,0]=19
 with torch.no_grad():
  y=m(x,c);z,st=m(x[:,:16],c,carry=True);q,st=m(x[:,16:],c,st,True);chunk=(torch.cat([z,q],1)-y).abs().max().item();x2=x.clone();x2[:,16:]=(x2[:,16:]+1)%19;causal=(m(x2,c)[:,:16]-y[:,:16]).abs().max().item();cond=(m.encode_caption(c)[0]-m.encode_caption(c)[1]).abs().max().item();p=(y.exp().sum(-1)-1).abs().max().item() if v=='mean_factor' else None
 assert chunk<1e-4 and causal<1e-5 and cond>1e-5 and abs(n-1700000)<300 and (p is None or p<1e-5)
 m.train();loss=F.cross_entropy(m(x,c).flatten(0,1),torch.randint(0,19,(64,)));loss.backward();assert all(torch.isfinite(a.grad).all() for a in m.parameters() if a.grad is not None)
 r.append(dict(arm=arm,variant=v,params=n,chunk_max=chunk,causal_max=causal,caption_delta=cond,normalization_error=p));print(r[-1],flush=True)
open('preflight.json','w').write(json.dumps(r,indent=2))
