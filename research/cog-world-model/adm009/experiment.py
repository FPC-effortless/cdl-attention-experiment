"""ADM-009 joint learned basis + recurrent reliability/revision; paired controls."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import model as core
P=Path(__file__).resolve().parent

def features(r):
 x,v,u=r.unbind(-1);return torch.stack([v,-x,-x**3,-torch.sin(2*x),u],-1)
def data(seed,n,s=32,q=16,h=128,ood=False):
 g=np.random.default_rng(seed)
 def law():
  p=np.stack([g.uniform(.72,.94,n),g.uniform(.04,.12,n),g.uniform(.005,.038,n),g.uniform(.002,.04,n),g.uniform(.07,.19,n)],-1)
  if ood:p[:,2:4]*=1.35
  return p
 p1,p2=law(),law();sw=g.random(n)<.5;change=np.where(sw,g.integers(s//3,2*s//3+1,n),0);p1=np.where(sw[:,None],p1,p2)
 def rows(t):return np.stack([g.uniform(-1.8,1.8,(n,t)),g.uniform(-.5,.5,(n,t)),g.uniform(-1,1,(n,t))],-1)
 def phi(r):x,v,u=np.moveaxis(r,-1,0);return np.stack([v,-x,-x**3,-np.sin(2*x),u],-1)
 support=rows(s);pp=np.where(np.arange(s)[None,:,None]<change[:,None,None],p1[:,None],p2[:,None]);y=(phi(support)*pp).sum(-1);noise=g.random((n,s))<.12;observed=y+g.normal(0,.008,(n,s))+noise*g.normal(0,.35,(n,s));query=rows(q);qy=(phi(query)*p2[:,None]).sum(-1)
 x=g.uniform(-1.25,1.25,n);v=g.uniform(-.2,.2,n);initial=np.stack([x,v],-1);action=g.uniform(-1,1,(n,h));pos=[]
 for a in action.T:v=(phi(np.stack([x,v,a],-1))*p2).sum(-1);x=x+v;pos.append(x.copy())
 return tuple(torch.tensor(z,dtype=torch.float32) for z in [support,observed,query,qy,initial,action,np.stack(pos,1),change,noise])
class Basis(nn.Module):
 def __init__(self):super().__init__();self.net=nn.Sequential(nn.Linear(3,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,8))
 def forward(self,r):return self.net(r)
class Gate(nn.Module):
 def __init__(self,kind,d=128):
  super().__init__();self.kind=kind;core.D=d;self.emb=nn.Linear(4,d)
  if kind=='cog':
   self.local=core.Local();self.layers=nn.ModuleList([core.CogLayer(1580 if d==128 else 5100) for _ in range(2)]);self.sides=nn.ModuleList([core.Side() for _ in range(2)]);self.payload=nn.ModuleList([nn.Linear(8,8) for _ in range(2)])
  elif kind=='gqa':self.layers=nn.ModuleList([core.GQA(1770 if d==128 else 5650) for _ in range(2)])
  elif kind=='gru':self.gru=nn.GRU(d,340 if d==128 else 1030,2,batch_first=True)
  self.norm=nn.LayerNorm(340 if kind=='gru' and d==128 else 1030 if kind=='gru' else d);self.head=nn.Linear(self.norm.normalized_shape[0],2);nn.init.zeros_(self.head.weight);self.head.bias.data[:]=torch.tensor([2.,3.8])
 def forward(self,r,y):
  z=self.emb(torch.cat([r,y[...,None]],-1));h=z
  if self.kind=='cog':
   q=torch.cat([z.new_zeros(len(z),4,z.shape[-1]),z],1);h=self.local.trunk(torch.cat([q[:,k:k+z.shape[1]] for k in range(5)],-1));k=self.local.key(h);v=self.local.val(h);ty=self.local.typ(h);p=ty.softmax(-1);h=z+self.local.out(torch.cat([k*p[...,1:].sum(-1,keepdim=True),v*p[...,1:2]],-1));ax=(ty,self.local.keyhead(k),self.local.valhead(v))
   for layer,side,payload in zip(self.layers,self.sides,self.payload):ex,_=side(h);h,_=layer(h,ax,payload,None,ex)
  elif self.kind=='gqa':
   for l in self.layers:h,_=l(h)
  elif self.kind=='gru':h,_=self.gru(h)
  w,ret=self.head(self.norm(h)).sigmoid().unbind(-1);return .01+.99*w,.7+.3*ret
class Model(nn.Module):
 def __init__(self,kind,d=128):super().__init__();self.basis=Basis();self.gate=Gate(kind,d) if kind!='plain' else None
 def identify(self,r,y):
  z=self.basis(r)
  if self.gate is None:w=torch.ones_like(y);ret=torch.ones_like(y)
  else:w,ret=self.gate(r,y)
  rev=ret.flip(1).cumprod(1).flip(1)/ret;return solve(z,y,w*rev)
def solve(z,y,w=None):
 if w is None:w=torch.ones_like(y)
 return torch.linalg.solve(z.transpose(1,2)@(z*w[...,None])+.001*torch.eye(z.shape[-1],device=z.device),z.transpose(1,2)@(y*w)[...,None]).squeeze(-1)
def huber(z,y,window=0):
 if window:z,y=z[:,-window:],y[:,-window:]
 p=solve(z,y)
 for _ in range(8):p=solve(z,y,(.025/(y-(z*p[:,None]).sum(-1)).abs().clamp_min(1e-7)).clamp_max(1))
 return p
def rollout(b,p,initial,action):
 x,v=initial.unbind(-1);outs=[]
 for u in action.unbind(1):v=(b(torch.stack([x,v,u],-1))*p).sum(-1);x=x+v;outs.append(x)
 return torch.stack(outs,1)
def metrics(pred,actual):
 fail=(~torch.isfinite(pred)|(pred.abs()>10)).any(1);z=torch.nan_to_num(pred,nan=10,posinf=10,neginf=-10).clamp(-10,10);return {'nrmse':float(((z-actual).square().mean()/actual.square().mean()).sqrt()),'diverged':float(fail.float().mean())}
@torch.no_grad()
def evaluate(m,seed,n=256,ood=False):
 m.eval();r,y,q,qy,initial,ac,truth,change,mask=data(seed,n,h=128,ood=ood);out={};z=m.basis(r);params={'neural':(m.basis,torch.cat([m.identify(r[i:i+32],y[i:i+32]) for i in range(0,n,32)])),'learned_basis_huber':(m.basis,huber(z,y,16)),'known_basis_huber':(features,huber(features(r),y,16)),'known_basis_all':(features,huber(features(r),y))}
 for k,(b,p) in params.items():
  pr=rollout(b,p,initial,ac);out[k]={'query_rmse':float(((b(q)*p[:,None]).sum(-1)-qy).square().mean().sqrt()),'24':metrics(pr[:,:24],truth[:,:24]),'128':metrics(pr,truth),'switch24':metrics(pr[change>0,:24],truth[change>0,:24]),'stationary24':metrics(pr[change==0,:24],truth[change==0,:24])}
 return out
def train(kind,seed,steps,d,init_dir):
 torch.manual_seed(seed);torch.set_num_threads(1);torch.set_num_interop_threads(1);m=Model(kind,d);opt=torch.optim.AdamW(m.parameters(),lr=.0005);name=f'{kind}_{d}_{seed}';curve=[];start=time.monotonic()
 if init_dir:
  old=801+(seed%3);ck=torch.load(Path(init_dir)/f'basis_128_{old}.pt',weights_only=True,map_location='cpu');m.basis.load_state_dict(ck['model'])
 print('START',name,sum(p.numel() for p in m.parameters()),flush=True)
 for j in range(steps):
  m.train();r,y,q,qy,ini,ac,truth,change,mask=data(410000000+seed*10000+j,16,h=8);p=m.identify(r,y);yp=(m.basis(q)*p[:,None]).sum(-1);pr=rollout(m.basis,p,ini,ac);loss=(yp-qy).square().mean()+.25*(pr-truth).square().mean();opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  if j+1 in [1,50,100,200,400,600,1000,1600,2400,steps]:
   ev=evaluate(m,411000+seed,n=96);curve.append({'step':j+1,'loss':float(loss.detach()),'dev':ev,'elapsed_s':time.monotonic()-start});print(name,j+1,ev['neural']['24'],ev['neural']['switch24'],flush=True);torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'step':j+1},P/(name+'.pt'));(P/(name+'.json')).write_text(json.dumps({'kind':kind,'seed':seed,'width':d,'steps':j+1,'parameters':sum(p.numel() for p in m.parameters()),'curve':curve},indent=2))
 final={'kind':kind,'seed':seed,'width':d,'steps':steps,'parameters':sum(p.numel() for p in m.parameters()),'curve':curve,'audit':evaluate(m,412000+seed,n=256),'ood':evaluate(m,413000+seed,n=256,ood=True)};(P/(name+'.json')).write_text(json.dumps(final,indent=2));print('DONE',name,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('kind',choices=['cog','gru','gqa','plain']);p.add_argument('--seed',type=int,default=901);p.add_argument('--steps',type=int,default=600);p.add_argument('--width',type=int,default=128);p.add_argument('--init-dir',default='');a=p.parse_args();train(a.kind,a.seed,a.steps,a.width,a.init_dir)
