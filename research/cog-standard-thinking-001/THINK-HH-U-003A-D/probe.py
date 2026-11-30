import json,hashlib,math,itertools
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from run003 import make,make_worlds,render,flatten_state,count,SHA
P=Path(__file__).resolve().parent
ARMS=['NN','SS','RR','BB']; VIEWS=['bank','full']; SEEDS=[3401,3407,3413]
class Probe(nn.Module):
 def __init__(self):
  super().__init__();self.qemb=nn.Embedding(256,16);self.q=nn.Sequential(nn.Linear(48,128),nn.GELU(),nn.Linear(128,128));self.mem=nn.Sequential(nn.Linear(800,128),nn.GELU());self.out=nn.Sequential(nn.Linear(384,128),nn.GELU(),nn.Linear(128,256))
 def forward(self,m,q):
  a=self.mem(m);b=self.q(self.qemb(q).flatten(-2));return self.out(torch.cat([a,b,a*b],-1))
@torch.inference_mode()
def features(arm):
 m=make(arm).eval();parent=P/'runs'/arm/'weights.safetensors';rec=json.loads((parent.parent/'receipt.json').read_text());assert SHA(parent)==rec['weights_sha'];m.load_state_dict(load_file(str(parent)),strict=True)
 tr,dev=make_worlds();out={}
 for split,worlds in [('train',tr),('dev',dev)]:
  x,y=zip(*(render(w,rev) for rev in (False,True) for w in worlds));x=torch.tensor(x);y=torch.tensor(y);bank=[];full=[]
  for b in x.split(64):
   _,M=m(b[:,0,:-3],carry=True)
   v=torch.cat([s[1].reshape(len(b),-1) for s in M[0]],-1);u=torch.cat([t.reshape(len(b),-1) for t in flatten_state(M) if t.is_floating_point()],-1)
   assert v.shape[-1]==512 and u.shape[-1]<=800
   bank.append(F.pad(v,(0,800-v.shape[-1])));full.append(F.pad(u,(0,800-u.shape[-1])))
  out[split]={'bank':torch.cat(bank),'full':torch.cat(full),'query':x[:,:,-3:],'target':y}
 return out
@torch.inference_mode()
def score(m,b,q,y):
 n=len(y);p=m(b[:,None].expand(-1,2,-1).reshape(-1,800),q.flatten(0,1)).argmax(-1).reshape(-1,2);good=p==y
 return {'n':n,'answers':int(good.sum()),'pairs':int(good.all(-1).sum()),'switches':int((p[:,0]!=p[:,1]).sum()),'pred':p.tolist()}
def run(arm):
 ft=features(arm);results=[]
 for view in VIEWS:
  a=ft['train'][view];mean=a.mean(0);scale=a.std(0).clamp(min=.01);norm=lambda t:(t-mean)/scale
  tr=norm(a);dev=norm(ft['dev'][view]);q=ft['train']['query'];y=ft['train']['target'];dq=ft['dev']['query'];dy=ft['dev']['target'];n=len(dy)//2
  for seed in SEEDS:
   torch.manual_seed(seed);m=Probe();opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01);rng=np.random.default_rng(seed);log=[]
   for i in range(512):
    ix=torch.tensor(rng.integers(len(tr),size=32));z=m(tr[ix,None].expand(-1,2,-1).reshape(-1,800),q[ix].flatten(0,1));loss=F.cross_entropy(z,y[ix].flatten());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    if (i+1)%128==0:log.append([i+1,float(loss.detach())])
   m.eval();panels={'original':score(m,dev[:n],dq[:n],dy[:n]),'reversed':score(m,dev[n:],dq[n:],dy[n:]),'memory_zero':score(m,norm(torch.zeros_like(ft['dev'][view][:n])),dq[:n],dy[:n]),'query_fixed':score(m,dev[:n],dq[:n,:1].expand(-1,2,-1),dy[:n]),'memory_shuffled':score(m,dev[:n].roll(1,0),dq[:n],dy[:n])}
   folder=P/'probes'/f'{arm}-{view}-{seed}';folder.mkdir(parents=True,exist_ok=False);save_file({**{k:v.detach().contiguous() for k,v in m.state_dict().items()},'normalization.mean':mean.contiguous(),'normalization.scale':scale.contiguous()},str(folder/'weights.safetensors'));row={'arm':arm,'view':view,'seed':seed,'parameters':count(m),'steps':512,'targets':512*64,'parent_sha':SHA(P/'runs'/arm/'weights.safetensors'),'checkpoint_sha':SHA(folder/'weights.safetensors'),'panels':panels,'loss_log':log};(folder/'result.json').write_text(json.dumps(row,separators=(',',':')));print(arm,view,seed,{k:v['pairs'] for k,v in panels.items()},flush=True)
if __name__=='__main__':
 import sys
 torch.set_num_threads(1);torch.set_num_interop_threads(1);run(sys.argv[1])
