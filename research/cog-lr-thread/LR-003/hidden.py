import itertools,sys,json,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from experiment import ROOT,cache,maps,N,Reasoner,MAX
P=[''.join(p) for n in range(1,6) for p in itertools.product('FG',repeat=n)]
PROG=torch.tensor([[ord(x)-70 for x in p]+[2]*(MAX+1-len(p)) for p in P]);DEP=torch.tensor([len(p) for p in P])
assert PROG.max()==2 and len(P)==62

def tables(mp,n):
 # Enumerate complete behavior of each hypothesized program across all 8 query states.
 b=len(mp); ix=torch.arange(b)[:,None]; z=torch.arange(8)[None,:].expand(b,-1);out=[]
 for p in P[:n]:
  h=z
  for ch in p:h=mp[ix,ord(ch)-70,h]
  out.append(h)
 return torch.stack(out,1)
def data(g,n,kind,train,depth=None):
 lo,hi=(0,N) if train else (N,len(maps));ids=torch.randint(lo,hi,(n,2),generator=g);ids[:,1]=torch.where(ids[:,0]==ids[:,1],(ids[:,1]-lo+1)%(hi-lo)+lo,ids[:,1]);mp=maps[ids];bank=cache[kind]['slots'][ids];ix=torch.arange(n);perm=torch.rand(n,8,generator=g).argsort(-1);ds=perm[:,:4];q=perm[:,4];c=14 if train or depth<=3 else 62;T=tables(mp,c);r=torch.randint(c,(n,),generator=g) if depth is None else torch.randint(2**depth-2,2**(depth+1)-2,(n,),generator=g);truth=T[ix,r];out=truth.gather(1,ds);y=truth[ix,q];matches=(T.gather(2,ds[:,None].expand(-1,c,-1))==out[:,None]).all(-1);ys=T.gather(2,q[:,None,None].expand(-1,c,1)).squeeze(-1);ident=(~matches|(ys==y[:,None])).all(-1);return bank,mp,ds,out,q,y,r,matches,ident,ids
class Inducer(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Linear(128+64,128),nn.GELU(),nn.Linear(128,128),nn.GELU(),nn.Linear(128,14))
 def forward(self,b,ds,ys):return self.net(torch.cat([b.flatten(1),F.one_hot(ds,8).flatten(1).float(),F.one_hot(ys,8).flatten(1).float()],1))
@torch.no_grad()
def learned_maps(m,b):
 n=len(b);b=b[:,None].expand(-1,8,-1,-1,-1).reshape(n*8,2,8,8);q=torch.arange(8).repeat(n);p=torch.zeros(n*8,MAX+1,dtype=torch.long);out=[]
 for op in (0,1):
  p[:,0]=op;p[:,1:]=2;z,_=m(b,q,p,1);out.append(z[:,1].argmax(-1).reshape(n,8))
 return torch.stack(out,1)
@torch.no_grad()
def exec_program(m,b,q,r):
 p=PROG[r];d=DEP[r];z,h=m(b,q,p,int(d.max()));stop=torch.where(h>0,torch.arange(h.shape[1])[None,:],MAX+1).min(-1).values;return z[torch.arange(len(q)),stop.clamp(max=z.size(1)-1)].argmax(-1),stop
@torch.no_grad()
def evaluate(m,ind,kind,seed):
 rows=[];g=torch.Generator().manual_seed(888392);t=time.monotonic()
 for depth in range(1,6):
  c=14 if depth<=3 else 62
  for _ in range(8):
   b,mp,ds,out,q,y,r,match,ident,ids=data(g,128,kind,False,depth);ix=torch.arange(len(q));learned=learned_maps(m,b);T=tables(learned,c);support=(T.gather(2,ds[:,None].expand(-1,c,-1))==out[:,None]).all(-1);sel=support.float().argmax(-1);oracle=match.float().argmax(-1);pr,stop=exec_program(m,b,q,sel);oracle_ans=tables(mp,c)[ix,oracle,q];direct=ind(b,ds,out).argmax(-1) if depth<=3 else torch.full_like(sel,-1);direct_ans,_=exec_program(m,b,q,direct.clamp(min=0));direct_ans=torch.where(direct>=0,direct_ans,-1)
   for j in range(len(q)):
    rows.append(dict(depth=depth,maps=ids[j].tolist(),demo_x=ds[j].tolist(),demo_y=out[j].tolist(),q=int(q[j]),target=int(y[j]),rule=int(r[j]),identifiable=bool(ident[j]),unique_program=int(match[j].sum())==1,matching_programs=int(match[j].sum()),learned_matches=int(support[j].sum()),selected=int(sel[j]),search_answer=int(pr[j]),search_stop=int(stop[j]),oracle_answer=int(oracle_ans[j]),direct_program=int(direct[j]),direct_answer=int(direct_ans[j]),learned_maps_exact=bool((learned[j]==mp[j]).all())))
  
 summary=[]
 for d in range(1,6):
  rr=[r for r in rows if r['depth']==d];iden=[r for r in rr if r['identifiable']];s=dict(depth=d,n=len(rr),identifiable=len(iden),unique_program=sum(r['unique_program'] for r in rr),map_exact=sum(r['learned_maps_exact'] for r in rr),search_coverage=sum(r['learned_matches']>0 for r in rr),search_correct=sum(r['search_answer']==r['target'] for r in rr),search_ident_correct=sum(r['search_answer']==r['target'] for r in iden),oracle_correct=sum(r['oracle_answer']==r['target'] for r in rr),rule_exact=sum(r['selected']==r['rule'] for r in rr),direct_correct=sum(r['direct_answer']==r['target'] for r in rr),direct_ident_correct=sum(r['direct_answer']==r['target'] for r in iden),direct_rule_exact=sum(r['direct_program']==r['rule'] for r in rr));summary.append(s)
 tag=f'hidden_{kind}_{seed}';(ROOT/f'{tag}_predictions.json').write_text(json.dumps(rows));return summary,time.monotonic()-t

def train(kind,seed):
 torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+100);m=Reasoner('structured');m.load_state_dict(torch.load(ROOT/f'{kind}_structured_end_{seed}.pt',weights_only=True));m.eval();ind=Inducer();opt=torch.optim.AdamW(ind.parameters(),lr=.001);t=time.monotonic();log=[]
 for i in range(600):
  b,mp,ds,out,q,y,r,match,ident,ids=data(g,128,kind,True);opt.zero_grad(set_to_none=True);logits=ind(b,ds,out);loss=-torch.logsumexp(logits.log_softmax(-1).masked_fill(~match,-torch.inf),-1).mean();loss.backward();opt.step()
  if (i+1)%200==0:log.append(dict(step=i+1,loss=float(loss.detach())));print(kind,seed,log[-1],flush=True)
 tt=time.monotonic()-t;torch.save(ind.state_dict(),ROOT/f'hidden_{kind}_{seed}.pt');s,ev=evaluate(m,ind,kind,seed);r=dict(kind=kind,seed=seed,steps=600,episodes=76800,inducer_params=sum(p.numel() for p in ind.parameters()),seconds=tt,eval_seconds=ev,log=log,summary=s,programs=P);(ROOT/f'hidden_{kind}_{seed}.json').write_text(json.dumps(r,indent=2));print(kind,seed,'complete',s,flush=True)
if __name__=='__main__':train(sys.argv[1],int(sys.argv[2]))
