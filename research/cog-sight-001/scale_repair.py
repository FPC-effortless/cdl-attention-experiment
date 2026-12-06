"""SIGHT-004: independent size-prior and IoU-quality ranking interventions.
No new parameters, no labels or boxes supplied at inference."""
import argparse,sys,math
import torch
from torch.nn import functional as F
from torchvision.ops import box_iou,generalized_box_iou
from scipy.optimize import linear_sum_assignment
import train,repair_objective
from pyramid import PyramidSight

class ScaleSight(PyramidSight):
    def __init__(self,mode='relational',prior=False):
        super().__init__(mode,'pyramid');self.prior=prior
    def readout(self,x,pos):
        if not self.prior:return super().readout(x,pos)
        p=self.box(x)
        # Fixed geometry-only initialization bias, not a size constraint.
        # Identical learned tensors and no extra trainable parameters.
        offset=p.new_full((1,p.shape[1],1),math.log(.10/.90))
        offset[:,:144]=math.log(.35/.65)
        center=(pos+(p[...,:2].sigmoid()-.5)*.5).clamp(0,1)
        size=(p[...,2:]+offset).sigmoid()
        return self.cls(x),torch.cat([(center-size/2).clamp(0,1),(center+size/2).clamp(0,1)],-1)

def quality_loss(weights):
    def loss(logits,boxes,targets):
        losses=[]
        for l,b,t in zip(logits,boxes,targets):
            t=t.to(l.device);t=t[t[:,5]==0];cls=l[:,:20];classes=t[:,0].long();gt=t[:,1:5];obj=-l[:,20]
            target=torch.zeros_like(obj);pos=torch.zeros_like(obj,dtype=torch.bool)
            semantic=cls.sum()*0;reg=b.sum()*0
            if len(t):
                with torch.no_grad():
                    cost=-cls.softmax(-1)[:,classes]*obj.sigmoid()[:,None]+5*torch.cdist(b,gt,p=1)-2*generalized_box_iou(b,gt)
                    i,j=linear_sum_assignment(cost.detach().cpu().numpy());i=torch.as_tensor(i,device=l.device);j=torch.as_tensor(j,device=l.device)
                    pos[i]=True;target[i]=box_iou(b[i],gt[j]).diag().clamp(0,1)
                semantic=F.cross_entropy(cls[i],classes[j],weight=torch.as_tensor(weights,dtype=l.dtype,device=l.device))
                reg=5*F.l1_loss(b[i],gt[j])+2*(1-generalized_box_iou(b[i],gt[j]).diag()).mean()
            raw=F.binary_cross_entropy_with_logits(obj,target,reduction='none');neg=~pos
            objloss=(raw[pos].mean() if pos.any() else raw.sum()*0)+(raw[neg].mean() if neg.any() else raw.sum()*0)
            losses.append(objloss+semantic+reg)
        return torch.stack(losses).mean()
    return loss
def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--intervention',choices=['prior','quality','both'],required=True);a,rest=p.parse_known_args()
    train.Sight=lambda mode:ScaleSight(mode,a.intervention in ('prior','both'))
    if a.intervention in ('quality','both'):repair_objective.loss_factory=quality_loss
    sys.argv=[sys.argv[0],*rest];repair_objective.main()
if __name__=='__main__':main()
