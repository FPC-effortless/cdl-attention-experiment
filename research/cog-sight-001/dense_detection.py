"""SIGHT-005: FCOS-inspired dense supervision on the existing COG spatial backbone.
All three backbones share exactly the same geometry decoder and supervision.
This is not a reproduction of the published FCOS model.
"""
import argparse,sys,json
from pathlib import Path
import torch
from torch.nn import functional as F
from torchvision.ops import sigmoid_focal_loss,generalized_box_iou_loss,batched_nms
import train
from pyramid import PyramidSight

def grid(device,dtype):
    loc=[];steps=[]
    for n in (12,24):
        t=(torch.arange(n,device=device,dtype=dtype)+.5)/n
        yy,xx=torch.meshgrid(t,t,indexing='ij')
        loc.append(torch.stack([xx,yy],-1).reshape(-1,2))
        steps.append(torch.full((n*n,),1/n,device=device,dtype=dtype))
    return torch.cat(loc),torch.cat(steps)

class DenseSight(PyramidSight):
    def __init__(self,mode):
        super().__init__(mode,'pyramid')
        with torch.no_grad():self.cls.bias[:20].fill_(-4.59511985013459);self.cls.bias[20].zero_()
    def readout(self,x,pos):
        if x.shape[1]!=720:raise ValueError('SIGHT-005 expects 192px input')
        raw=self.box(x)
        _,step=grid(raw.device,raw.dtype)
        # positive distances from patch center to four object boundaries.
        d=F.softplus(raw)*step[None,:,None]*3
        boxes=torch.cat([pos-d[...,:2],pos+d[...,2:]],-1).clamp(0,1)
        return self.cls(x),boxes

def assign(g,pos,step):
    # Training annotation assignment only; no target-conditioned forward path.
    n=len(pos)
    if not len(g):
        return torch.zeros(n,dtype=torch.bool,device=pos.device),torch.zeros(n,dtype=torch.long,device=pos.device),torch.zeros(n,4,device=pos.device,dtype=pos.dtype)
    boxes=g[:,1:5]
    ltrb=torch.cat([pos[:,None,:]-boxes[None,:,:2],boxes[None,:,2:]-pos[:,None,:]],-1)
    wh=boxes[:,2:]-boxes[:,:2];area=wh.prod(-1);mid=(boxes[:,2:]+boxes[:,:2])/2
    inside=ltrb.min(-1).values>0
    central=(pos[:,None,:]-mid[None,:,:]).abs().max(-1).values<=1.5*step[:,None]
    # Fine and coarse overlap near threshold; smallest eligible box resolves overlap.
    scale=(wh.max(-1).values[None,:]<=.35)&(step[:,None]<.06) | (wh.max(-1).values[None,:]>=.25)&(step[:,None]>.06)
    cost=area.expand(n,-1).masked_fill(~(inside&central&scale),float('inf'))
    best,idx=cost.min(1);positive=best.isfinite()
    return positive,idx,ltrb[torch.arange(n,device=pos.device),idx]

def loss(logits,boxes,targets):
    pos,step=grid(logits.device,logits.dtype);total=logits.sum()*0;reg=boxes.sum()*0;ctr=logits.sum()*0;count=0;weight_sum=logits.new_zeros(())
    for l,b,t in zip(logits,boxes,targets):
        t=t.to(l.device);g=t[t[:,5]==0];difficult=t[t[:,5]!=0]
        positive,idx,dist=assign(g,pos,step)
        cls_target=torch.zeros_like(l[:,:20])
        if len(difficult):
            db=difficult[:,1:5];inside=((pos[:,None,:]>=db[None,:,:2])&(pos[:,None,:]<=db[None,:,2:])).all(-1).any(-1)
            valid=~inside|positive
        else:valid=torch.ones_like(positive)
        if positive.any():
            rows=torch.where(positive)[0];j=idx[rows];cls_target[rows,g[j,0].long()]=1
            d=dist[rows].clamp_min(1e-8);w=((torch.minimum(d[:,0],d[:,2])/torch.maximum(d[:,0],d[:,2]))*(torch.minimum(d[:,1],d[:,3])/torch.maximum(d[:,1],d[:,3]))).sqrt()
            ctr=ctr+F.binary_cross_entropy_with_logits(l[rows,20],w,reduction='sum')
            reg=reg+(generalized_box_iou_loss(b[rows],g[j,1:5],reduction='none')*w).sum()
            weight_sum=weight_sum+w.sum();count+=int(rows.numel())
        total=total+sigmoid_focal_loss(l[valid,:20],cls_target[valid],alpha=.25,gamma=2,reduction='sum')
    return total/max(count,1)+ctr/max(count,1)+reg/weight_sum.clamp_min(1.)

@torch.inference_mode()
def evaluate(m,loader,dev,out):
    m.eval();records=[]
    for x,t,ids in loader:
        l,b=m(x.to(dev));s,c=(l[...,:20].sigmoid()*l[...,20:].sigmoid()).sqrt().max(-1)
        for i,id in enumerate(ids):
            # Shared class-aware NMS on full candidates, then common 64 cap.
            keep=batched_nms(b[i],s[i],c[i],.5)[:64]
            pred=torch.cat([c[i,keep,None],s[i,keep,None],b[i,keep]],-1).cpu().tolist()
            records.append({'id':id,'gt':t[i].tolist(),'pred':pred})
    out.write_text(json.dumps(records));return train.score(records)

@torch.inference_mode()
def bench(m,loader,dev):
    import time,numpy as np
    base=original_bench(m,loader,dev);elapsed=[]
    for i,(x,_,_) in enumerate(loader):
        if i>=51:break
        x=x[:1].to(dev);train.sync(dev);t=time.perf_counter()
        l,b=m(x);s,c=(l[0,:,:20].sigmoid()*l[0,:,20:].sigmoid()).sqrt().max(-1)
        keep=batched_nms(b[0],s,c,.5)[:64]
        result=torch.cat([c[keep,None],s[keep,None],b[0,keep]],-1)
        train.sync(dev)
        if i:elapsed.append((time.perf_counter()-t)*1000)
    base['tensor_to_detections_ms_median']=float(np.median(elapsed))
    base['tensor_to_detections_ms_samples']=elapsed
    return base
original_bench=train.bench

def train_assignment_audit(root):
    ds=train.Data(root,'train',192);pos,step=grid(torch.device('cpu'),torch.float32)
    covered=total=assigned=0;size_counts=torch.zeros(3,dtype=torch.long);size_covered=size_counts.clone()
    import xml.etree.ElementTree as ET
    for path in ds.ds.targets:
        a=ET.parse(path).getroot();w=float(a.findtext('size/width'));h=float(a.findtext('size/height'));g=[]
        for o in a.findall('object'):
            if int(o.findtext('difficult','0')):continue
            b=o.find('bndbox');g.append([train.CLASSES.index(o.findtext('name')),(float(b.findtext('xmin'))-1)/w,(float(b.findtext('ymin'))-1)/h,float(b.findtext('xmax'))/w,float(b.findtext('ymax'))/h,0])
        g=torch.tensor(g,dtype=torch.float32).reshape(-1,6)
        if not len(g):continue
        positive,idx,_=assign(g,pos,step);hits=idx[positive].unique();total+=len(g);covered+=len(hits);assigned+=int(positive.sum())
        area=(g[:,3:5]-g[:,1:3]).prod(-1);bins=torch.bucketize(area,torch.tensor([.02,.15]),right=True)
        size_counts+=torch.bincount(bins,minlength=3);size_covered+=torch.bincount(bins[hits],minlength=3)
    return {'objects':total,'objects_assigned':covered,'positive_locations':assigned,'size_counts':size_counts.tolist(),'size_assigned':size_covered.tolist()}

def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--root',type=Path,default=Path('data'));p.add_argument('--out',type=Path,required=True);p.add_argument('--size',type=int,default=192);a,_=p.parse_known_args()
    if a.size!=192:raise ValueError('fixed 192px geometry')
    a.root.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    stats=train_assignment_audit(a.root);print(json.dumps({'training_assignment':stats}),flush=True)
    train.Sight=DenseSight;train.loss=loss;train.evaluate=evaluate;train.bench=bench
    train.main()
    (a.out/'assignment.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
