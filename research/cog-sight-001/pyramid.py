"""COG-SIGHT-003: preserve a fine spatial stream without expanding global workspace.
Paired coarse vs multiscale models have identical trainable tensors."""
import argparse,sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import train,repair_objective
from model import Sight

class PyramidSight(Sight):
    def __init__(self,mode='relational',scale='pyramid'):
        super().__init__(mode)
        self.scale=scale
        self.lateral=nn.Conv2d(48,64,1)
        self.fuse=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,64),nn.GELU())
        self.detail_norm=nn.LayerNorm(64)
    def grid(self,f):
        h,w=f.shape[-2:]
        yy,xx=torch.meshgrid((torch.arange(h,device=f.device,dtype=f.dtype)+.5)/h,(torch.arange(w,device=f.device,dtype=f.dtype)+.5)/w,indexing='ij')
        return torch.stack([xx,yy],-1).reshape(1,h*w,2)
    def encode(self,img):
        fine=self.stem[:9](img);coarse=self.stem[9:](fine)
        b,d,h,w=coarse.shape;pos=self.grid(coarse)
        x=coarse.flatten(2).transpose(1,2)+self.coord(pos)
        states=[]
        for unit in self.units:
            x,s=unit(x,h,w)
            if s is not None:states.append(s)
        x=self.norm(x)
        lat=self.lateral(fine)
        def fuse(a,b,pos):
            return self.detail_norm(a+self.fuse(torch.cat([a,b],-1))+self.coord(pos))
        pooled=F.adaptive_avg_pool2d(lat,(h,w)).flatten(2).transpose(1,2)
        c=fuse(x,pooled,pos)
        if self.scale=='coarse':return c,pos,states
        highpos=self.grid(lat)
        context=F.interpolate(x.transpose(1,2).reshape(b,d,h,w),size=lat.shape[-2:],mode='bilinear',align_corners=False).flatten(2).transpose(1,2)
        f=fuse(context,lat.flatten(2).transpose(1,2),highpos)
        return torch.cat([c,f],1),torch.cat([pos,highpos],1),states
    # Same shared class, center and size readout at all resolutions as parent.

def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--scale',choices=['coarse','pyramid'],required=True);a,rest=p.parse_known_args()
    train.Sight=lambda mode:PyramidSight(mode,a.scale)
    sys.argv=[sys.argv[0],*rest];repair_objective.main()
if __name__=='__main__':main()
