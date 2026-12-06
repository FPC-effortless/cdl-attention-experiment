"""Objective-only repair: preserve Sight architecture, train data, epochs and seed.
Use disjoint objectness and conditional class terms over the existing 21 outputs."""
import argparse, json, os, sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.ops import generalized_box_iou
import train

def train_counts(root,size):
    ds=train.Data(root,'train',size)
    counts=np.zeros(20,dtype=np.int64)
    for f in ds.ds.targets:
        for o in ET.parse(f).getroot().findall('object'):
            if int(o.findtext('difficult','0'))==0:
                counts[train.CLASSES.index(o.findtext('name'))]+=1
    if np.any(counts==0):raise ValueError('missing training class')
    return counts

def loss_factory(weights):
    def loss(logits,boxes,targets):
        losses=[]
        for l,b,t in zip(logits,boxes,targets):
            t=t.to(l.device);t=t[t[:,5]==0];classes=t[:,0].long();gt=t[:,1:5]
            obj=-l[:,20];target=torch.zeros_like(obj)
            cls=l[:,:20];reg=b.sum()*0;semantic=cls.sum()*0
            if len(t):
                with torch.no_grad():
                    cost=-cls.softmax(-1)[:,classes]*obj.sigmoid()[:,None]+5*torch.cdist(b,gt,p=1)-2*generalized_box_iou(b,gt)
                    i,j=linear_sum_assignment(cost.detach().cpu().numpy());i=torch.as_tensor(i,device=l.device);j=torch.as_tensor(j,device=l.device)
                target[i]=1
                semantic=F.cross_entropy(cls[i],classes[j],weight=torch.as_tensor(weights,dtype=l.dtype,device=l.device))
                reg=5*F.l1_loss(b[i],gt[j])+2*(1-generalized_box_iou(b[i],gt[j]).diag()).mean()
            raw=F.binary_cross_entropy_with_logits(obj,target,reduction='none');pos=target.bool();neg=~pos
            # Equal aggregate importance for foreground and background, independent of patch count.
            objloss=(raw[pos].mean() if pos.any() else raw.sum()*0)+(raw[neg].mean() if neg.any() else raw.sum()*0)
            losses.append(objloss+semantic+reg)
        return torch.stack(losses).mean()
    return loss

@torch.inference_mode()
def evaluate(m,loader,dev,out):
    m.eval();records=[]
    for x,t,ids in loader:
        l,b=m(x.to(dev));s,c=(l[...,:20].softmax(-1)*(-l[...,20:]).sigmoid()).max(-1)
        for i,id in enumerate(ids):
            top=s[i].argsort(descending=True)[:64]
            pred=torch.cat([c[i,top,None],s[i,top,None],b[i,top]],-1).cpu().tolist()
            records.append({'id':id,'gt':t[i].tolist(),'pred':pred})
    out.write_text(json.dumps(records));return train.score(records)

def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--objective',choices=['factorized','balanced'],required=True)
    a,rest=p.parse_known_args()
    q=argparse.ArgumentParser(add_help=False);q.add_argument('--root',type=Path,default=Path('data'));q.add_argument('--out',type=Path,required=True);q.add_argument('--size',type=int,default=192);b,_=q.parse_known_args(rest)
    b.root.mkdir(parents=True,exist_ok=True);counts=train_counts(b.root,b.size)
    weights=np.ones(20,dtype=np.float32)
    if a.objective=='balanced':
        weights=np.sqrt(counts.mean()/counts).clip(.25,4).astype(np.float32)
    print(json.dumps({'objective':a.objective,'train_class_counts':counts.tolist(),'class_weights':weights.tolist()}),flush=True)
    train.loss=loss_factory(weights);train.evaluate=evaluate
    sys.argv=[sys.argv[0],*rest];train.main()
    (b.out/'objective.json').write_text(json.dumps({'objective':a.objective,'train_class_counts':counts.tolist(),'weights':weights.tolist()},indent=2))
if __name__=='__main__':main()
