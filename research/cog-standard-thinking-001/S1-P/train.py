import argparse,hashlib,json,math,random,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from model import NativeLM,count
from contextual_cog import ContextCOG
P=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
class GRU(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(256,128);self.r=nn.GRU(128,512,batch_first=True);self.proj=nn.Linear(512,128);self.norm=nn.LayerNorm(128)
 def forward(self,x):return F.linear(self.norm(self.proj(self.r(self.emb(x))[0])),self.emb.weight)
def make(arm,parents):
 if arm=='GRU-scratch':return GRU(),None
 kind=arm.removeprefix('REPAIR009-');m=NativeLM(kind) if kind in ('HH','U','A0') else ContextCOG(kind);p=parents/arm/'model.safetensors';rec=json.loads((p.parent/'model_receipt.json').read_text());assert sha(p)==rec['sha256'];m.load_state_dict(load_file(str(p)),strict=True);assert count(m)==rec['parameters'];return m,rec['sha256']
def tensorize(panel,device):return torch.tensor([[list(p.encode()) for p in f['prompts']] for f in panel],device=device),torch.tensor([f['targets'] for f in panel],device=device)
@torch.inference_mode()
def evaluate(m,panels,dev):
 m.eval();metrics={};preds={}
 for name,(x,y) in panels.items():
  ys=[];lp=[];restr=[]
  for xs,ts in zip(x.split(8),y.split(8)):
   z=m(xs.flatten(0,1))[:,-1,:].reshape(len(xs),4,256);ys.append(z.argmax(-1).cpu());lp.append(F.log_softmax(z.float(),-1).gather(-1,ts.unsqueeze(-1)).squeeze(-1).cpu());restr.append(z[:,:,49:57].argmax(-1).cpu()+49)
  a=torch.cat(ys);b=y.cpu();r=torch.cat(restr);good=a.eq(b);rg=r.eq(b);l=torch.cat(lp)
  metrics[name]={'n':len(b),'correct':int(good.sum()),'strict':int(good.all(-1).sum()),'restricted_correct':int(rg.sum()),'restricted_strict':int(rg.all(-1).sum()),'revision_A':int((good[:,0]&good[:,2]).sum()),'retention_B':int((good[:,1]&good[:,3]).sum()),'nll':float(-l.mean())};preds[name]={'prediction':a.tolist(),'restricted':r.tolist(),'target':b.tolist(),'target_logp':l.tolist()}
 losses=[]
 for a in dev.split(16):losses.extend(F.cross_entropy(m(a[:,:-1]).transpose(1,2),a[:,1:],reduction='none').mean(1).cpu().tolist())
 metrics['language_bpb']=float(np.mean(losses)/math.log(2));preds['language_window_nll']=losses;return metrics,preds
def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',required=True);p.add_argument('--parents',type=Path,required=True);p.add_argument('--steps',type=int,default=256);p.add_argument('--threads',type=int,default=2);p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int,default=202611290213);p.add_argument('--out',type=Path,default=P/'runs');args=p.parse_args();torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed%2**32)
 lock=json.loads((P/'LOCK.json').read_text());assert all(sha(P/k)==v for k,v in lock['files'].items());assert args.steps in lock['allowed_steps'] and args.seed in lock['allowed_seeds'] and args.arm in lock['arms'];device=torch.device(args.device)
 m,parent=make(args.arm,args.parents);assert parent==lock['arms'][args.arm];m=m.to(device);optimizer=torch.optim.AdamW(m.parameters(),lr=.001,betas=(.9,.95),weight_decay=.01)
 panels={k:tensorize(v,device) for k,v in json.loads((P/'facts.json').read_text()).items()};train=panels.pop('train');ld=np.load(P/'language_tape.npz');lt=torch.tensor(ld['train'],dtype=torch.long,device=device);dev=torch.tensor(ld['dev'],dtype=torch.long,device=device)
 out=args.out/args.arm/str(args.seed);out.mkdir(parents=True,exist_ok=False);t=time.perf_counter();initial,ip=evaluate(m,panels,dev);(out/'initial.json').write_text(json.dumps({'metrics':initial,'predictions':ip})+'\n');print(args.arm,'INITIAL',initial,flush=True)
 tape=np.random.default_rng(args.seed);step=0;log=[];m.train()
 while step<args.steps:
  perm=tape.permutation(len(train[0]));lang=tape.permutation(len(lt));assert len(perm)==len(lang)==1024
  for i in range(0,len(perm),4):
   fi=torch.as_tensor(perm[i:i+4],device=device);li=torch.as_tensor(lang[i:i+4],device=device);x=train[0][fi].flatten(0,1);y=train[1][fi].flatten();a=lt[li];optimizer.zero_grad(set_to_none=True);f=F.cross_entropy(m(x)[:,-1],y);l=F.cross_entropy(m(a[:,:-1]).transpose(1,2),a[:,1:]);(f+.25*l).backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);optimizer.step();step+=1
   if step%16==0 or step==args.steps:
    entry={'step':step,'fact_loss':float(f.detach()),'language_loss':float(l.detach()),'gradient_norm':float(gn),'seconds':time.perf_counter()-t};log.append(entry);print(args.arm,entry,flush=True)
   if step>=args.steps:break
 state={k:v.detach().cpu().contiguous() for k,v in m.state_dict().items()};save_file(state,str(out/'model.safetensors'));torch.save({'optimizer':optimizer.state_dict(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None,'numpy_rng':tape.bit_generator.state,'python_rng':random.getstate(),'step':step},out/'restart.pt')
 rec={'arm':args.arm,'seed':args.seed,'steps':step,'parameters':count(m),'parent_sha256':parent,'checkpoint_sha256':sha(out/'model.safetensors'),'restart_sha256':sha(out/'restart.pt'),'lock_sha256':sha(P/'LOCK.json'),'torch':torch.__version__,'device':str(device),'fact_targets':step*16,'fact_prompt_bytes':step*16*train[0].shape[-1],'language_targets':step*4*64,'optimizer':'fresh AdamW .001 betas .9/.95 wd .01 clip 1.0','loss':'answer CE + .25 * language CE','seconds_to_checkpoint':time.perf_counter()-t,'scope':'local engineering screen; no release admission'};(out/'receipt.json').write_text(json.dumps(rec,indent=2)+'\n');(out/'train_log.json').write_text(json.dumps(log,indent=2)+'\n')
 restored,_=make(args.arm,args.parents);restored.load_state_dict(load_file(str(out/'model.safetensors')),strict=True);restored=restored.to(device);final,preds=evaluate(restored,panels,dev);(out/'final.json').write_text(json.dumps({'metrics':final,'predictions':preds})+'\n');print(args.arm,'FINAL',final,flush=True)
if __name__=='__main__':main()
