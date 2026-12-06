"""Official VOC 2007 train/val detection experiment and common scorer.
No synthetic data, no test split, no labels/boxes supplied at inference."""
import argparse, hashlib, json, platform, random, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision.datasets import VOCDetection
from torchvision.datasets import voc
from torchvision.transforms import functional as TF
from torchvision.ops import box_iou, generalized_box_iou
from scipy.optimize import linear_sum_assignment
from model import Sight
CLASSES='aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor'.split()
voc.DATASET_YEAR_DICT['2007']['url']='https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar'

class Data(Dataset):
    def __init__(self,root,split,size):
        self.ds=VOCDetection(root,year='2007',image_set=split,download=split=='train')
        self.size=size
    def __len__(self):return len(self.ds)
    def __getitem__(self,i):
        image,t=self.ds[i];w,h=image.size
        a=t['annotation'];rows=[]
        for o in a.get('object',[]):
            b=o['bndbox'];rows.append([CLASSES.index(o['name']), (float(b['xmin'])-1)/w,(float(b['ymin'])-1)/h,float(b['xmax'])/w,float(b['ymax'])/h,int(o['difficult'])])
        target=torch.tensor(rows,dtype=torch.float32).reshape(-1,6)
        x=TF.to_tensor(TF.resize(image.convert('RGB'),[self.size,self.size],antialias=True))
        return (x-.5)/.5,target,Path(self.ds.images[i]).stem
def collate(rows):
    x,t,i=zip(*rows);return torch.stack(x),list(t),list(i)
def loss(logits,boxes,targets):
    losses=[]
    for l,b,t in zip(logits,boxes,targets):
        t=t.to(l.device);t=t[t[:,5]==0];classes=t[:,0].long();gt=t[:,1:5]
        lab=torch.full((len(l),),20,dtype=torch.long,device=l.device)
        if len(t):
            with torch.no_grad():
                cost=-l.softmax(-1)[:,classes]+5*torch.cdist(b,gt,p=1)-2*generalized_box_iou(b,gt)
                i,j=linear_sum_assignment(cost.detach().cpu().numpy())
                i=torch.as_tensor(i,device=l.device);j=torch.as_tensor(j,device=l.device)
            lab[i]=classes[j];reg=5*F.l1_loss(b[i],gt[j])+2*(1-generalized_box_iou(b[i],gt[j]).diag()).mean()
        else:reg=b.sum()*0
        weights=l.new_ones(21);weights[-1]=.1
        losses.append(F.cross_entropy(l,lab,weight=weights)+reg)
    return torch.stack(losses).mean()
def score(records):
    # VOC 2007 eleven-point interpolated AP at IoU .50; difficult matches ignored.
    ap={};recalls={}
    for c,name in enumerate(CLASSES):
        gt={r['id']:np.array([g[1:] for g in r['gt'] if int(g[0])==c],dtype=float).reshape(-1,5) for r in records}
        n=sum(int((g[:,4]==0).sum()) for g in gt.values())
        if n==0:raise ValueError('missing class '+name)
        seen={k:set() for k in gt}
        pred=sorted([(p[1],r['id'],p[2:]) for r in records for p in r['pred'] if int(p[0])==c],key=lambda x:-x[0])
        tp=[];fp=[]
        for s,i,b in pred:
            g=gt[i];b=np.asarray(b)
            if len(g):
                lo=np.maximum(g[:,:2],b[:2]);hi=np.minimum(g[:,2:4],b[2:4]);inter=np.maximum(hi-lo,0).prod(1)
                union=(g[:,2:4]-g[:,:2]).clip(0).prod(1)+np.maximum(b[2:]-b[:2],0).prod()-inter
                iou=inter/np.maximum(union,1e-12);j=int(iou.argmax())
                if iou[j]>=.5:
                    if g[j,4]:continue
                    good=j not in seen[i];seen[i].add(j);tp.append(int(good));fp.append(int(not good));continue
            tp.append(0);fp.append(1)
        t=np.cumsum(tp);f=np.cumsum(fp);r=t/n;p=t/np.maximum(t+f,1)
        ap[name]=float(np.mean([p[r>=v].max() if np.any(r>=v) else 0 for v in np.linspace(0,1,11)]))
        recalls[name]=float(r[-1]) if len(r) else 0.
    return {'map50_voc07':float(np.mean(list(ap.values()))),'ap_by_class':ap,'mean_recall':float(np.mean(list(recalls.values())))}
def sync(d):
    if d.type=='cuda':torch.cuda.synchronize()
@torch.inference_mode()
def evaluate(m,loader,dev,out):
    m.eval();records=[]
    for x,t,ids in loader:
        l,b=m(x.to(dev));s,c=l.softmax(-1)[...,:20].max(-1)
        for i,id in enumerate(ids):
            top=s[i].argsort(descending=True)[:64]
            pred=torch.cat([c[i,top,None],s[i,top,None],b[i,top]],-1).cpu().tolist()
            records.append({'id':id,'gt':t[i].tolist(),'pred':pred})
    out.write_text(json.dumps(records));return score(records)
@torch.inference_mode()
def bench(m,loader,dev):
    m.eval();times=[];cache_times=[];nbytes=None
    for i,(x,_,_) in enumerate(loader):
        if i>=51:break
        x=x[:1].to(dev);sync(dev);t=time.perf_counter();feat,pos,mem=m.encode(x);m.readout(feat,pos);sync(dev);ms=(time.perf_counter()-t)*1000
        sync(dev);t=time.perf_counter();m.readout(feat,pos);sync(dev);cm=(time.perf_counter()-t)*1000
        nbytes=sum(v.numel()*v.element_size() for v in [feat,pos,*mem])
        if i:times.append(ms);cache_times.append(cm)
    return {'batch1_model_ms_median':float(np.median(times)),'cached_head_ms_median':float(np.median(cache_times)),'retained_feature_and_workspace_bytes':nbytes,'samples_ms':times}
def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['relational','ungated','local','attention'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--device',choices=['cpu','cuda'],required=True);p.add_argument('--epochs',type=int,default=50);p.add_argument('--size',type=int,default=192);p.add_argument('--batch',type=int,default=16);p.add_argument('--root',type=Path,default=Path('data'));p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('GPU required; no CPU fallback')
    if a.epochs<1:raise ValueError('positive epoch count required')
    torch.set_num_threads(2);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed);dev=torch.device(a.device)
    a.root.mkdir(parents=True,exist_ok=True);a.out.mkdir(parents=True,exist_ok=False)
    tr=Data(a.root,'train',a.size);va=Data(a.root,'val',a.size)
    assert len(tr)==2501 and len(va)==2510
    assert set(tr.ds.images).isdisjoint(va.ds.images)
    gen=torch.Generator().manual_seed(a.seed+10000)
    train=DataLoader(tr,batch_size=a.batch,shuffle=True,generator=gen,collate_fn=collate,num_workers=0)
    val=DataLoader(va,batch_size=a.batch,collate_fn=collate,num_workers=0)
    m=Sight(a.mode).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=.01)
    config={'mode':a.mode,'seed':a.seed,'epochs':a.epochs,'size':a.size,'batch':a.batch,'params':sum(p.numel() for p in m.parameters()),'torch':torch.__version__,'hardware':torch.cuda.get_device_name() if dev.type=='cuda' else platform.machine(),'train_ids_sha256':hashlib.sha256('\n'.join(Path(x).stem for x in tr.ds.images).encode()).hexdigest(),'val_ids_sha256':hashlib.sha256('\n'.join(Path(x).stem for x in va.ds.images).encode()).hexdigest()}
    (a.out/'run.json').write_text(json.dumps(config,indent=2));best=-1.;total=0.;samples=0;digest=hashlib.sha256()
    for e in range(1,a.epochs+1):
        m.train();sync(dev);start=time.perf_counter();ls=0.
        for x,t,ids in train:
            digest.update(('\n'.join(ids)+'\n').encode());x=x.to(dev);opt.zero_grad(set_to_none=True);l,b=m(x);z=loss(l,b,t);z.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();ls+=z.item()*len(x);samples+=len(x)
        sync(dev);total+=time.perf_counter()-start
        pred=a.out/f'val-{e:03d}.json';metrics=evaluate(m,val,dev,pred);r={'epoch':e,'train_loss':ls/len(tr),'train_seconds':total,'samples':samples,'validation':metrics}
        print(json.dumps(r),flush=True)
        with (a.out/'metrics.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
        ck={'epoch':e,'model':m.state_dict(),'optimizer':opt.state_dict(),'sampler_rng':gen.get_state(),'torch_rng':torch.get_rng_state(),'config':config}
        torch.save(ck,a.out/'latest.pt')
        if metrics['map50_voc07']>best:best=metrics['map50_voc07'];torch.save(ck,a.out/'best.pt')
    ck=torch.load(a.out/'best.pt',map_location=dev,weights_only=False);m.load_state_dict(ck['model'])
    final={'best_epoch':ck['epoch'],'validation':score(json.loads((a.out/f"val-{ck['epoch']:03d}.json").read_text())),'train_seconds':total,'training_samples':samples,'sample_order_sha256':digest.hexdigest(),'inference':bench(m,val,dev)}
    (a.out/'final.json').write_text(json.dumps(final,indent=2));print(json.dumps(final),flush=True)
if __name__=='__main__':main()
