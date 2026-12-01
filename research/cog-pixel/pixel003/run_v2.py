import argparse,json,time,hashlib,math
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from pixel_v2 import match_parameters,caption_ids

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
@torch.inference_mode()
def evaluate(m,p,c,ids,attrs,seed,out,split):
 m.eval();ys=p[ids].reshape(-1,256);xs=torch.cat((torch.full((len(ids),1),19),ys[:,:-1]),1);cs=c[ids];n=fg=nll=fg_nll=fg_acc=0
 for i in range(0,len(ids),8):
  y=ys[i:i+8];z=m(xs[i:i+8],cs[i:i+8]);ls=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').reshape_as(y);mask=y!=0;n+=y.numel();fg+=mask.sum().item();nll+=ls.sum().item();fg_nll+=ls[mask].sum().item();fg_acc+=((z.argmax(-1)==y)&mask).sum().item()
 idx=ids[:12];y=p[idx];cc=c[idx];pred=m.generate(cc,temperature=1.,generator=torch.Generator().manual_seed(seed+456));cond=m.encode_caption(cc);state=None;x=torch.full((len(idx),1),19);parts=[]
 for j in range(256):
  z,state=m(x,cond=cond,state=state,carry=True);x=z[:,-1].argmax(-1,keepdim=True);parts.append(x)
 greedy=torch.cat(parts,1).reshape(-1,16,16)
 def metrics(a):
  fg0=y!=0;fg1=a!=0;union=(fg0|fg1).sum((1,2));inter=(fg0&fg1).sum((1,2));hue=((a-1)//3==torch.tensor(attrs[idx,1])[:,None,None])&fg1
  return {'mean_iou':(inter/union.clamp_min(1)).float().mean().item(),'pixel_accuracy':(a==y).float().mean().item(),'foreground_exact':((a==y)&fg0).sum().item()/fg0.sum().item(),'predicted_foreground_fraction':fg1.float().mean().item(),'target_foreground_fraction':fg0.float().mean().item(),'requested_hue_fraction':hue.sum().item()/max(1,fg1.sum().item()),'nonempty':int(fg1.any(2).any(1).sum()),'exact_images':int((a==y).all(2).all(1).sum()),'n':len(idx)}
 np.savez_compressed(out/f'{split}_generation.npz',ids=idx,target=y.numpy(),sample=pred.numpy(),greedy=greedy.numpy());return {'teacher_forced_bpp':nll/n/math.log(2),'foreground_bpp':fg_nll/fg/math.log(2),'foreground_tf_acc':fg_acc/fg,'targets':n,'sample':metrics(pred),'greedy':metrics(greedy)}
def main():
 a=argparse.ArgumentParser();a.add_argument('--arm',required=True);a.add_argument('--variant',choices=['mean_flat','mean_factor'],default='mean_factor');a.add_argument('--seed',type=int,required=True);a.add_argument('--steps',type=int,default=96);a.add_argument('--batch',type=int,default=8);args=a.parse_args();torch.set_num_threads(1);torch.manual_seed(args.seed);np.random.seed(args.seed)
 out=Path('runs')/f'{args.arm}-{args.variant}-{args.seed}';out.mkdir(parents=True,exist_ok=False);data=np.load('procedural.npz');p=torch.from_numpy(data['pixels'].astype(np.int64));attrs=data['attrs'];caps=json.loads(Path('captions.json').read_text());c=torch.tensor([caption_ids(x,48) for x in caps]);train=np.flatnonzero(data['split']==0);rng=np.random.default_rng(args.seed+1234);order=rng.choice(train,(args.steps,args.batch),replace=True);np.save(out/'order.npy',order)
 devrng=np.random.default_rng(90210);panels={str(j):devrng.permutation(np.flatnonzero(data['split']==j))[:48] for j in (1,2)}
 m,ff,n=match_parameters(args.arm,colors=19,variant=args.variant);o=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.01);start=time.perf_counter();log=[];m.train();cfg={'arm':args.arm,'variant':args.variant,'seed':args.seed,'steps':args.steps,'batch':args.batch,'params':n,'ff':ff,'dataset_sha256':sha('procedural.npz'),'caption_sha256':sha('captions.json'),'order_sha256':sha(out/'order.npy'),'panels':{k:v.tolist() for k,v in panels.items()},'torch':str(torch.__version__),'optimizer':'AdamW lr 0.0005, 8-step linear warmup, constant after; clip=1','palette_size':19,'traversal':'raster','caption_bytes':48,'status':'procedural repair diagnostic only'};(out/'config.json').write_text(json.dumps(cfg,indent=2))
 for j,idx in enumerate(order,1):
  y=p[idx].reshape(-1,256);x=torch.cat((torch.full((len(idx),1),19),y[:,:-1]),1);o.zero_grad(set_to_none=True);o.param_groups[0]['lr']=.0005*min(1,j/8);z=m(x,c[idx]);loss=F.cross_entropy(z.flatten(0,1),y.flatten());loss.backward();g=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);o.step()
  if j==1 or j%16==0 or j==args.steps:
   row={'step':j,'loss':loss.item(),'grad':g.item(),'seconds':time.perf_counter()-start};log.append(row);(out/'train.json').write_text(json.dumps(log,indent=2));print(args.arm,args.seed,row,flush=True)
 train_s=time.perf_counter()-start;torch.save(m.state_dict(),out/'model.pt');res={'config':cfg,'train_seconds':train_s,'target_exposure':args.steps*args.batch*256,'checkpoint_sha256':sha(out/'model.pt')}
 for k,ids in panels.items():res[k]=evaluate(m,p,c,ids,attrs,args.seed,out,k)
 (out/'metrics.json').write_text(json.dumps(res,indent=2));print('DONE',args.arm,args.seed,flush=True)
if __name__=='__main__':main()
