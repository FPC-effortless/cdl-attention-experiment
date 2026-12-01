"""Atlas experiment runner. Real data and an approved rights receipt are required.
A single run uses a fixed step count and matched data order; official validation remains sealed.
No network downloads or paid jobs are launched by this script.
"""
import argparse,hashlib,json,math,time,zipfile,shutil
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from pixel_model import ARMS,match_parameters,caption_ids
ATLAS_SHA='6c9771d1f0db422d7f360f3104bef1fc3cfebf87b6caba2dc7b1a6c1bcb7f24b'
MEMBERS=('tokens.npy','palette.npy','captions.json','objects.json','split.npy')
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def unpack(archive,out):
    if sha(archive)!=ATLAS_SHA:raise ValueError('Atlas archive SHA256 mismatch; do not silently change dataset')
    out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name in MEMBERS:
            found=[n for n in z.namelist() if Path(n).name==name and not n.endswith('/')]
            if len(found)!=1:raise ValueError('missing/duplicate archive member '+name)
            with z.open(found[0]) as src,open(out/name,'wb') as dst:shutil.copyfileobj(src,dst)
    return {name:sha(out/name) for name in MEMBERS}
def split_groups(labels,split):
    # Deterministic subject-disjoint internal development; original validation stays untouched.
    table={}
    for l in set(labels):
        if not isinstance(l,str):raise ValueError('subject labels must be strings')
        table[l]=int(hashlib.sha256(('COG-PIXEL-001-DEV-v1:'+l).encode()).hexdigest()[:8],16)%20==0
    dev=np.array([table[l] for l in labels],dtype=bool)
    return np.flatnonzero((split==0)&~dev),np.flatnonzero((split==0)&dev)
class Atlas(Dataset):
    def __init__(self,tokens,captions,ids,traversal):
        self.tokens=tokens;self.captions=captions;self.ids=ids
        self.order=np.array([y*16+x for y in range(16) for x in (range(15,-1,-1) if traversal=='snake' and y%2 else range(16))])
    def __len__(self):return len(self.ids)
    def __getitem__(self,i):
        j=int(self.ids[i]);y=torch.tensor(self.tokens[j,self.order].astype(np.int64));x=torch.cat((torch.tensor([4096]),y[:-1]));c=torch.tensor(caption_ids(self.captions[j]));return x,y,c

def optimizers(model,name,lr):
    if name=='adamw':return [torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)]
    if not hasattr(torch.optim,'Muon'):raise RuntimeError('installed PyTorch does not expose Muon')
    mat=[];other=[]
    for n,p in model.named_parameters():
        if p.ndim==2 and not any(k in n for k in ('emb','xpos','ypos','axes')):mat.append(p)
        else:other.append(p)
    # Matrices and other parameters use disjoint optimizers; shared/tied embeddings use AdamW.
    return [torch.optim.Muon(mat,lr=lr,weight_decay=.01,adjust_lr_fn='match_rms_adamw'),torch.optim.AdamW(other,lr=lr,weight_decay=.01)]
@torch.inference_mode()
def eval_dev(model,loader,device,limit):
    model.eval();loss_sum=fg_sum=0.;n=fg=correct=0
    for i,(x,y,c) in enumerate(loader):
        if i>=limit:break
        x,y,c=x.to(device),y.to(device),c.to(device);z=model(x,c);loss=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').reshape_as(y)
        mask=y!=0;loss_sum+=loss.sum().item();fg_sum+=loss[mask].sum().item();n+=y.numel();fg+=mask.sum().item();correct+=((z.argmax(-1)==y)&mask).sum().item()
    if not n or not fg:raise RuntimeError('empty dev exposure or foreground')
    return {'target_pixels':n,'foreground_pixels':fg,'bits_per_pixel':loss_sum/n/math.log(2),'foreground_bits_per_pixel':fg_sum/fg/math.log(2),'foreground_teacher_forced_accuracy':correct/fg}
def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--rights-receipt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--traversal',choices=('raster','snake'),required=True);p.add_argument('--optimizer',choices=('adamw','muon'),default='adamw');p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,required=True);p.add_argument('--batch',type=int,default=32);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--warmup',type=int,default=1000);p.add_argument('--clip',type=float,default=1.0);p.add_argument('--dev-batches',type=int,default=100);p.add_argument('--device',default='cuda');args=p.parse_args()
    if min(args.steps,args.batch,args.dev_batches)<=0 or args.lr<=0 or args.warmup<0 or args.clip<0:raise ValueError('invalid budget')
    if not args.rights_receipt.is_file() or args.rights_receipt.stat().st_size==0:raise RuntimeError('rights review receipt must be supplied; this is not a legal verification')
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; do not silently substitute CPU')
    args.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(args.seed);torch.set_num_threads(2)
    hashes=unpack(args.archive,args.out/'data');data=args.out/'data';tokens=np.load(data/'tokens.npy',mmap_mode='r',allow_pickle=False);palette=np.load(data/'palette.npy',allow_pickle=False);split=np.load(data/'split.npy',allow_pickle=False).reshape(-1);captions=json.loads((data/'captions.json').read_text());subjects=json.loads((data/'objects.json').read_text())
    if tokens.shape!=(1409404,256) or palette.shape!=(4096,3) or len(captions)!=len(tokens) or len(subjects)!=len(tokens) or len(split)!=len(tokens):raise ValueError('dataset layout changed; inspect archive before admission')
    if not np.issubdtype(tokens.dtype,np.integer) or not set(np.unique(split)).issubset({0,1}) or int(tokens.min())<0 or int(tokens.max())>=4096:raise ValueError('invalid tokens/split')
    if int((split==0).sum())!=1405308 or int((split==1).sum())!=4096:raise ValueError('unexpected split counts')
    train_ids,dev_ids=split_groups(subjects,split);assert len(train_ids)>=args.batch and len(dev_ids)>0
    rng=torch.Generator().manual_seed(args.seed+1729);loader=DataLoader(Atlas(tokens,captions,train_ids,args.traversal),batch_size=args.batch,shuffle=True,generator=rng,drop_last=True);dev=DataLoader(Atlas(tokens,captions,dev_ids,args.traversal),batch_size=args.batch,shuffle=False)
    model,ff,n=match_parameters(args.arm,traversal=args.traversal);model=model.to(args.device);opt=optimizers(model,args.optimizer,args.lr)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()};cfg.update({'params':n,'ff':ff,'dataset_archive_sha256':ATLAS_SHA,'dataset_member_hashes':hashes,'rights_receipt_sha256':sha(args.rights_receipt),'train_rows':len(train_ids),'internal_dev_rows':len(dev_ids),'source_git_blob':'31c3555521469425d884c700aed01b48c4fab50e','torch':str(torch.__version__),'precision':'fp32','target_exposure':args.steps*args.batch*256,'train_ids_sha256':hashlib.sha256(train_ids.astype('<i8').tobytes()).hexdigest(),'dev_ids_sha256':hashlib.sha256(dev_ids.astype('<i8').tobytes()).hexdigest()})
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2));np.save(args.out/'palette.npy',palette)
    it=iter(loader);start=time.perf_counter();log=open(args.out/'train.jsonl','w');model.train()
    for step in range(1,args.steps+1):
        try:x,y,c=next(it)
        except StopIteration:it=iter(loader);x,y,c=next(it)
        x,y,c=x.to(args.device),y.to(args.device),c.to(args.device)
        scale=step/max(1,args.warmup) if step<=args.warmup else .1+.9*.5*(1+math.cos(math.pi*(step-args.warmup)/max(1,args.steps-args.warmup)))
        for o in opt:
            o.zero_grad(set_to_none=True)
            for g in o.param_groups:g['lr']=args.lr*scale
        z=model(x,c);loss=F.cross_entropy(z.flatten(0,1),y.flatten());loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),args.clip if args.clip>0 else float('inf'),error_if_nonfinite=True)
        for o in opt:o.step()
        if step==1 or step%100==0 or step==args.steps:
            row={'step':step,'pixels':step*args.batch*256,'loss_nats':loss.item(),'grad_norm':grad.item(),'seconds':time.perf_counter()-start};log.write(json.dumps(row)+'\n');log.flush();print(row,flush=True)
    log.close();metrics=eval_dev(model,dev,args.device,args.dev_batches);metrics['train_elapsed_seconds']=time.perf_counter()-start;metrics['status']='teacher-forced dev only; generation quality not qualified';(args.out/'dev.json').write_text(json.dumps(metrics,indent=2));torch.save({'state_dict':model.state_dict(),'config':cfg},args.out/'model.pt');(args.out/'CHECKPOINT_SHA256').write_text(sha(args.out/'model.pt')+'\n');print(metrics)
if __name__=='__main__':main()
