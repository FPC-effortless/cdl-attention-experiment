import sys,time,json
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
R=Path(__file__).parent; O=R.parent/'cog_lr_003';sys.path.insert(0,str(O))
from experiment import Reasoner,cache,maps,N,MAX
from policy import trans
M=maps.numpy();BS=256;STEPS=300

def data(r,n,train,d=None):
 lo,hi=(0,N) if train else (N,len(M));ids=r.integers(lo,hi,(n,2));ids[:,1]=np.where(ids[:,0]==ids[:,1],(ids[:,1]-lo+1)%(hi-lo)+lo,ids[:,1]);mp=M[ids];x=r.random((n,8)).argsort(1)[:,:5];ix=np.arange(n)[:,None];d=r.integers(1,4,n) if d is None else np.full(n,d);z=x.copy();p=np.ones(n,dtype=int)
 for k in range(d.max()):
  op=r.integers(2,size=n);a=d>k;z=np.where(a[:,None],mp[ix,op[:,None],z],z);p=np.where(a,p*2+op,p)
 return ids,mp,x,z[:,:4],z[:,4],p,d

def expand(mp,s):return mp[np.arange(len(s))[:,None,None,None],np.arange(2)[None,None,:,None],s[:,:,None,:]].reshape(len(s),-1,s.shape[-1])
def soft(m,k,ids):return trans(m,cache[k]['slots'][torch.from_numpy(ids)]).numpy()
def dist(mp,s,g):
 d=np.full(len(s),4);z=s[:,None];d[(s==g).all(1)]=0
 for j in range(1,4):
  z=expand(mp,z);d[(d==4)&(z==g[:,None]).all(-1).any(1)]=j
 return d
class Rank(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(259,96),nn.GELU(),nn.Linear(96,96),nn.GELU(),nn.Linear(96,5))
 def forward(self,t,s,g):
  a=F.one_hot(s,8).float();b=F.one_hot(g,8).float();c=torch.einsum('bsi,boij->bsoj',a,t);dots=torch.cat([(a*b).sum(-1).mean(-1,keepdim=True),(c*b[:,:,None]).sum(-1).mean(1)],-1);return self.net(torch.cat([t.flatten(1),a.flatten(1),b.flatten(1),c.flatten(1),dots],-1))
def predict(net,t,s,g):return net(torch.from_numpy(t),torch.from_numpy(s.astype('int64')),torch.from_numpy(g.astype('int64')))
def fit(m,k,seed):
 torch.manual_seed(seed+4000);r=np.random.default_rng(seed+4000);net=Rank();opt=torch.optim.AdamW(net.parameters(),lr=.001);t=time.perf_counter();logs=[];counts=np.zeros(5,int)
 for i in range(STEPS):
  ids,mp,x,g,*_=data(r,BS,True);T=soft(m,k,ids);assert np.array_equal(T.argmax(-1),mp);s=x[:,:4].copy();ix=np.arange(BS)[:,None];p=r.integers(0,5,BS)
  for j in range(4):s=np.where((p>j)[:,None],mp[ix,r.integers(2,size=(BS,1)),s],s)
  v=s.copy();p=r.integers(0,4,BS)
  for j in range(3):v=np.where((p>j)[:,None],mp[ix,r.integers(2,size=(BS,1)),v],v)
  g=np.where((r.random(BS)<.5)[:,None],v,g);d=dist(mp,s,g);counts+=np.bincount(d,minlength=5);z=predict(net,T,s,g);loss=F.cross_entropy(z,torch.from_numpy(d));opt.zero_grad();loss.backward();opt.step()
  if (i+1)%60==0:logs.append([i+1,float(loss.detach()),float((z.argmax(1)==torch.from_numpy(d)).float().mean())]);print(k,seed,logs[-1],flush=True)
 tag=f'{k}_{seed}';torch.save(net.state_dict(),R/f'{tag}_ranker.pt');(R/f'{tag}_train.json').write_text(json.dumps(dict(examples=int(counts.sum()),counts=counts.tolist(),parameters=sum(p.numel() for p in net.parameters()),seconds=time.perf_counter()-t,logs=logs)));return net.eval()

def brute(mp,x,g):
 n=len(x);z=x[:,None];p=np.zeros(n,int);a=np.full(n,-1);bits=np.zeros(n,int);e=np.zeros(n,int)
 for d in range(1,9):
  z=expand(mp,z);ok=(z[:,:,:4]==g[:,None]).all(-1);j=ok.argmax(1);new=ok.any(1)&(p==0);e+=(p==0)*z.shape[1];p[new]=2**d+j[new];a[new]=z[np.arange(n),j,4][new];bits|=np.bitwise_or.reduce(np.where(ok,1<<z[:,:,4],0),axis=1)
 return p,a,bits,e

def merge(mp,x,g):
 mp=mp.tolist();g=tuple(g);front=[(tuple(x),1)];seen=set();e=0;p=0;a=-1;first=0;bits=0
 for d in range(1,9):
  nxt=[]
  for s,pr in front:
   for op in (0,1):
    z=tuple(mp[op][i] for i in s);e+=1
    if z in seen:continue
    seen.add(z);nxt.append((z,pr*2+op))
    if z[:4]==g:
     bits|=1<<z[4]
     if not p:p=pr*2+op;a=z[4];first=e
  front=nxt
  if not front:break
 return p,a,bits,first,e,len(seen)

@torch.no_grad()
def beam(mp,T,x,g,w,net):
 n=len(x);a=np.full(n,-1);p=np.zeros(n,int);e=np.zeros(n,int);sc=np.zeros(n,int);ix=np.arange(n);z=x[:,None];pr=np.ones((n,1),int)
 for d in range(1,9):
  if not len(ix):break
  c=expand(mp[ix],z);cp=(pr[:,:,None]*2+np.arange(2)).reshape(len(ix),-1);e[ix]+=c.shape[1];valid=(c[:,:,:4]==g[ix,None]).all(-1);ok=valid.any(1);j=np.where(valid,cp,10000).argmin(1);p[ix[ok]]=cp[np.arange(len(ix)),j][ok];a[ix[ok]]=c[np.arange(len(ix)),j,4][ok];ix=ix[~ok];c=c[~ok];cp=cp[~ok]
  if not len(ix) or d==8:break
  if c.shape[1]<=w:z=c;pr=cp;continue
  mismatch=(c[:,:,:4]!=g[ix,None]).sum(-1)
  if net is None:score=mismatch
  else:
   q=c.shape[1];ss=c[:,:,:4].reshape(-1,4);gg=np.repeat(g[ix],q,0);tt=np.repeat(T[ix],q,0);probs=np.concatenate([predict(net,tt[i:i+4096],ss[i:i+4096],gg[i:i+4096]).softmax(-1).numpy() for i in range(0,len(ss),4096)]).reshape(len(ix),q,5);score=(probs*np.arange(5)).sum(-1)+.01*mismatch;sc[ix]+=q
  o=np.lexsort((cp,score),axis=1)[:,:w];z=np.take_along_axis(c,o[:,:,None],1);pr=np.take_along_axis(cp,o,1)
 return np.column_stack([a,p,e,sc])
@torch.no_grad()
def replay(m,k,ids,q,p):
 out=np.full(len(q),-1);stops=0
 for d in range(1,9):
  jj=np.where((p>=2**d)&(p<2**(d+1)))[0]
  for j in range(0,len(jj),256):
   i=jj[j:j+256];prog=torch.full((len(i),MAX+1),2,dtype=torch.long);prog[:,:d]=torch.from_numpy(((p[i,None]>>np.arange(d-1,-1,-1))&1));z,h=m(cache[k]['slots'][torch.from_numpy(ids[i])],torch.from_numpy(q[i]),prog,d);stop=torch.where(h>0,torch.arange(d+1)[None],MAX+1).min(1).values;stops+=int((stop==d).sum());out[i]=z[torch.arange(len(i)),stop.clamp(max=d)].argmax(-1).numpy()
 return out,stops

def eval(m,net,k,seed):
 r=np.random.default_rng(2026112904);ids,mp,x,g,y,truth,d=[np.concatenate(t) for t in zip(*[data(r,512,False,i) for i in range(1,9)])];T=soft(m,k,ids);hard=T.argmax(-1);assert np.array_equal(hard,mp);n=len(x);t=time.perf_counter();p,a,bits,e=brute(mp,x,g);bt=time.perf_counter()-t;assert ((bits&(1<<y))>0).all();ident=(bits&(bits-1))==0;t=time.perf_counter();me=np.array([merge(m,s,gg) for m,s,gg in zip(hard,x,g)]);mt=time.perf_counter()-t;assert np.array_equal(me[:,:3],np.column_stack((p,a,bits)));rows=dict(ids=ids,x=x,goal=g,y=y,truth=truth,depth=d,ref=a,ref_pid=p,bits=bits,bfs_edges=e,merge=me);summary=dict(kind=k,seed=seed,n=n,reference_correct=int((a==y).sum()),ident_n=int(ident.sum()),early_bfs_edges=int(e.sum()),merged_first_edges=int(me[:,3].sum()),merged_full_edges=int(me[:,4].sum()),brute_seconds=bt,merged_full_seconds=mt,methods={})
 def save(tag,z,t):
  rows[tag]=z;aa,pp,ee,sc=z.T;good=pp>0
  for dd in range(1,9):
   ii=np.where((pp>=2**dd)&(pp<2**(dd+1)))[0];s=x[ii].copy()
   for j in range(dd):s=hard[ii[:,None],((pp[ii]>>(dd-j-1))&1)[:,None],s]
   assert np.array_equal(s[:,:4],g[ii]) and np.array_equal(s[:,4],aa[ii])
  s=dict(correct=int((aa==y).sum()),solved=int(good.sum()),ident_correct=int(((aa==y)&ident).sum()),edges=int(ee.sum()),scores=int(sc.sum()),seconds=t,by_depth=[dict(depth=i,correct=int(((aa==y)&(d==i)).sum()),solved=int((good&(d==i)).sum()),edges=int(ee[d==i].sum())) for i in range(1,9)]);summary['methods'][tag]=s;print(k,seed,tag,s['correct'],s['solved'],s['edges']/n,flush=True)
 for method in ('mismatch','learned'):
  for w in (1,2,4,8,16):
   t=time.perf_counter();z=beam(hard,T,x,g,w,net if method=='learned' else None);dt=time.perf_counter()-t;save(f'{method}_{w}',z,dt)
   if method=='learned' and w==4:
    h=z.copy();f=h[:,1]==0;h[f,0]=me[f,1];h[f,1]=me[f,0];h[f,2]+=me[f,3];save('hybrid',h,None);summary['fallbacks']=int(f.sum());out,s=replay(m,k,ids,x[:,4],h[:,1]);out2,s2=replay(m,k,ids,x[:,4],me[:,0]);rows['replay_hybrid']=out;rows['replay_merge']=out2;summary['replay']=[int((out==h[:,0]).sum()),s,int((out2==a).sum()),s2]
 np.savez_compressed(R/f'{k}_{seed}_predictions.npz',**rows);(R/f'{k}_{seed}_eval.json').write_text(json.dumps(summary,indent=2));print(k,seed,'DONE',summary['reference_correct'],summary['ident_n'],me[:,3].mean(),me[:,4].mean(),flush=True)
if __name__=='__main__':
 k=sys.argv[1];seed=int(sys.argv[2]);m=Reasoner('structured');m.load_state_dict(torch.load(O/f'{k}_structured_end_{seed}.pt',weights_only=True));m.eval();net=fit(m,k,seed);eval(m,net,k,seed)
