import argparse,time,json
import torch,numpy as np
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
import run as a,extend as b,invariance as d
P=a.P;SHA=a.SHA;ARMS=['attention','attn_recency']
def train(arm,seed):
 torch.manual_seed(seed);m,parent=b.make(arm,seed);out=P/'d_control_runs'/f'{arm}-{seed}';out.mkdir(parents=True,exist_ok=False);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);tapes={(s,n):a.load(P/'invariance_tapes'/f'train-{seed}-{s}-{n}.npz') for s in (0,1) for n in d.loads};schedule=[(s,n) for n in d.loads for s in (0,1)];log=[];start=time.perf_counter();m.train()
 for step in range(d.STEPS):
  s,n=schedule[step%10];t=tapes[s,n];i=(step//10)*d.B;sl=slice(i,i+d.B);x=torch.cat((t['x'][sl],t['ax'][sl]));q=t['q'][sl];q=torch.cat((q,q));y=torch.cat((t['y'][sl],t['ay'][sl]));z=m(x,q);ce=F.cross_entropy(z.flatten(0,1),y.flatten());opt.zero_grad(set_to_none=True);ce.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1);assert torch.isfinite(gn);opt.step()
  if (step+1)%200==0:log.append([step+1,float(ce.detach()),float(gn)]);print(arm,seed,log[-1],flush=True)
 trainsec=time.perf_counter()-start;save_file({k:v.detach().contiguous() for k,v in m.state_dict().items()},str(out/'weights.safetensors'));torch.save({'optimizer':opt.state_dict(),'rng':torch.get_rng_state(),'step':d.STEPS},out/'resume.pt');m2,_=b.make(arm,seed);m2.load_state_dict(load_file(str(out/'weights.safetensors')),strict=True);r={};p={}
 for f in sorted((P/'invariance_tapes').glob('*.npz')):
  if f.name.startswith('train'):continue
  r[f.stem],p[f.stem]=a.evalset(m2,a.load(f),arm)
 np.savez_compressed(out/'predictions.npz',**p);res={'arm':arm,'seed':seed,'params':sum(p.numel() for p in m.parameters()),'steps':d.STEPS,'answer_targets':d.STEPS*d.B*4,'train_seconds':trainsec,'log':log,'sha':SHA(out/'weights.safetensors'),'resume_sha':SHA(out/'resume.pt'),'parent_sha':parent,'prefit_sha':SHA(P/'D_CONTROL_PREFIT.json'),'metrics':r};(out/'result.json').write_text(json.dumps(res,indent=2));print('DONE',arm,seed,flush=True)
if __name__=='__main__':
 torch.set_num_threads(1);torch.set_num_interop_threads(1);p=argparse.ArgumentParser();p.add_argument('--arm',choices=ARMS);p.add_argument('--seed',type=int);x=p.parse_args();train(x.arm,x.seed)
