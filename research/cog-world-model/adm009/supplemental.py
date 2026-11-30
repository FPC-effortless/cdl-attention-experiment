"""Post-initial audit: strong empirical-prior robust control; streaming and planning checks."""
import json,glob,math
from pathlib import Path
import torch, numpy as np
import experiment as e
P=Path(__file__).parent
torch.set_num_threads(1);torch.set_num_interop_threads(1)

def prior():
 _,_,q,qy,*_=e.data(416000,4096,h=8);X=e.features(q).double();y=qy.double();theta=torch.linalg.lstsq(X,y[...,None]).solution.squeeze(-1);return theta.mean(0),theta.std(0).clamp_min(1e-4)

def robust(r,y,mu,sd,reg,decay,threshold):
 X=e.features(r).double();y=y.double();Z=X*sd;y0=y-(X*mu).sum(-1);t=torch.arange(X.shape[1],dtype=torch.float64);w0=decay**(t-(len(t)-1));A=torch.eye(5,dtype=torch.float64)*reg;z=torch.zeros((len(X),5),dtype=torch.float64)
 for i in range(8):
  w=w0*(threshold/(y0-(Z*z[:,None]).sum(-1)).abs().clamp_min(1e-9)).clamp_max(1) if i else w0.expand_as(y)
  z=torch.linalg.solve(Z.transpose(1,2)@(Z*w[...,None])+A,Z.transpose(1,2)@(y0*w)[...,None]).squeeze(-1)
 # Avoid unstable extrapolation using train-derived prior bounds; available only in supplied-basis control.
 return (mu+sd*z.clamp(-3.5,3.5)).float()

def fit_control():
 mu,sd=prior();r,y,q,qy,ini,ac,truth,*_=e.data(416001,1024,h=8);trials=[]
 for reg in [.0001,.001,.01,.1]:
  for decay in [.75,.85,.93,.97,1.]:
   for thr in [.015,.03,.06]:
    p=robust(r,y,mu,sd,reg,decay,thr);yp=(e.features(q)*p[:,None]).sum(-1);pr=e.rollout(e.features,p,ini,ac);loss=float((yp-qy).square().mean()+.25*(pr-truth).square().mean());trials.append((loss,reg,decay,thr))
 best=min(trials);return mu,sd,best,trials

def audit_control(mu,sd,best):
 res={}
 for panel,base,ood in [('initial_IID',412000,False),('initial_OOD',413000,True),('extended_IID',414000,False),('extended_OOD',415000,True)]:
  res[panel]={}
  for seed in [901,902,903]:
   r,y,q,qy,ini,ac,truth,change,_=e.data(base+seed,256,ood=ood);p=robust(r,y,mu,sd,*best[1:]);pr=e.rollout(e.features,p,ini,ac);res[panel][str(seed)]={'query_rmse':float(((e.features(q)*p[:,None]).sum(-1)-qy).square().mean().sqrt()),'24':e.metrics(pr[:,:24],truth[:,:24]),'128':e.metrics(pr,truth),'switch24':e.metrics(pr[change>0,:24],truth[change>0,:24]),'stationary24':e.metrics(pr[change==0,:24],truth[change==0,:24])}
 return res
@torch.no_grad()
def stream(m,r,y):
 g=m.gate;assert g.kind=='cog';ref_w,ref_ret=g(r,y);last=r.new_zeros(len(r),4,g.emb.out_features);states=[None]*2;sides=[None]*2;d=8;A=r.new_zeros(len(r),d,d);b=r.new_zeros(len(r),d);outs=[];rets=[]
 for i,j in zip([0,1,7,13,29],[1,7,13,29,r.shape[1]]):
  z=g.emb(torch.cat([r[:,i:j],y[:,i:j,None]],-1));q=torch.cat([last,z],1);last=q[:,-4:].clone();h=g.local.trunk(torch.cat([q[:,k:k+z.shape[1]] for k in range(5)],-1));k=g.local.key(h);v=g.local.val(h);ty=g.local.typ(h);p=ty.softmax(-1);h=z+g.local.out(torch.cat([k*p[...,1:].sum(-1,keepdim=True),v*p[...,1:2]],-1));ax=(ty,g.local.keyhead(k),g.local.valhead(v))
  for ix,(l,s,pay) in enumerate(zip(g.layers,g.sides,g.payload)):
   ex,sides[ix]=s(h,sides[ix]);h,states[ix]=l(h,ax,pay,states[ix],ex)
  w,ret=g.head(g.norm(h)).sigmoid().unbind(-1);w=.01+.99*w;ret=.7+.3*ret;outs.append(w);rets.append(ret);phi=m.basis(r[:,i:j]);yy=y[:,i:j]
  for k in range(j-i):
   x=phi[:,k];A=ret[:,k,None,None]*A+w[:,k,None,None]*x[:,:,None]*x[:,None,:];b=ret[:,k,None]*b+w[:,k,None]*x*yy[:,k,None]
 est=torch.linalg.solve(A+.001*torch.eye(d),b[...,None]).squeeze(-1);batch=m.identify(r,y);pred=(m.basis(r)*est[:,None]).sum(-1);p0=(m.basis(r)*batch[:,None]).sum(-1);bytes_per=sum(t.numel()*t.element_size() for t in [last,A,b,*[z for st in states for z in st],*[z for st in sides for z in st]])//len(r)
 return {'gate_max_abs':float((torch.cat(outs,1)-ref_w).abs().max()),'retention_max_abs':float((torch.cat(rets,1)-ref_ret).abs().max()),'coefficient_max_abs':float((est-batch).abs().max()),'support_prediction_max_abs':float((pred-p0).abs().max()),'state_bytes_fp32':bytes_per}
@torch.no_grad()
def planning(m,seed,mu,sd,best):
 # identical candidate sequences and hidden environmental laws, learned model never receives true candidate outcomes
 n=128;k=64;h=24;rs=417000+seed;r,y,q,qy,ini,ac,truth,change,_=e.data(rs,n,h=h);# reconstruct true law from noiseless independent query solely for simulator/evaluator
 law=torch.linalg.lstsq(e.features(q).double(),qy.double()[...,None]).solution.squeeze(-1).float();rng=np.random.default_rng(418000+seed);a=torch.tensor(rng.uniform(-1,1,(n*k,h)),dtype=torch.float32);goal=torch.tensor(rng.uniform(-.65,.65,n),dtype=torch.float32);z=ini.repeat_interleave(k,0);actual=e.rollout(e.features,law.repeat_interleave(k,0),z,a)[:,-1].reshape(n,k);cost=(actual-goal[:,None]).square()+.01*a.square().mean(1).reshape(n,k);best_cost=cost.min(1).values
 options={'neural':(m.basis,m.identify(r,y)),'prior_robust':(e.features,robust(r,y,mu,sd,*best[1:])),'known_cumulative':(e.features,e.huber(e.features(r),y))};out={}
 for label,(b,p) in options.items():
  pred=e.rollout(b,p.repeat_interleave(k,0),z,a)[:,-1].reshape(n,k);c=(pred-goal[:,None]).square()+.01*a.square().mean(1).reshape(n,k);sel=torch.nan_to_num(c,nan=float('inf'),posinf=float('inf')).argmin(1);real=cost[torch.arange(n),sel];out[label]={'goal_mae':float((actual[torch.arange(n),sel]-goal).abs().mean()),'regret':float((real-best_cost).mean()),'optimal':float((sel==cost.argmin(1)).float().mean())}
 return out
if __name__=='__main__':
 mu,sd,best,trials=fit_control();res={'prior_mean':mu.tolist(),'prior_sd':sd.tolist(),'development_best':best,'grid':trials,'audit':audit_control(mu,sd,best),'stream':{},'planning':{}}
 for path in sorted(P.glob('cog_128_*.pt')):
  seed=int(path.stem.split('_')[-1]);m=e.Model('cog',128);m.load_state_dict(torch.load(path,weights_only=True)['model']);m.eval();r,y,*_=e.data(419000+seed,32,s=64,h=8);res['stream'][str(seed)]=stream(m,r,y);res['planning'][str(seed)]=planning(m,seed,mu,sd,best)
 (P/'supplemental.json').write_text(json.dumps(res,indent=2));print('DONE',best,flush=True)
