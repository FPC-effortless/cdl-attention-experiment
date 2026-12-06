"""COG-SIGHT-001: bounded relational visual workspace, direct object-set readout.
Standalone new candidate; not a port of Mirage, not a pretrained model."""
import torch
from torch import nn
from torch.nn import functional as F

class SpatialUnit(nn.Module):
    def __init__(self,d,slots,mode):
        super().__init__()
        self.mode=mode;self.norm=nn.LayerNorm(d);self.local=nn.Conv2d(d,d,3,padding=1,groups=d)
        if mode=='attention':
            self.att=nn.MultiheadAttention(d,4,batch_first=True)
            width=2*d-round((4*d*d+4*d-(2*d*slots+2*slots+2*d*d+4*d+2))/(2*d+1))
        else:
            self.value=nn.Linear(d,d);self.out=nn.Linear(d,d);self.read=nn.Linear(d,1)
            if mode!='local':
                self.key=nn.Linear(d,slots);self.query=nn.Linear(d,slots)
                if mode!='ungated':self.write=nn.Linear(d,1)
            width=2*d+(round((2*d*slots+2*slots+d+1)/(2*d+1)) if mode=='local' else 0)
        self.mix=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,width),nn.GELU(),nn.Linear(width,d))
    def forward(self,x,h,w):
        b,n,d=x.shape
        x=x+self.local(x.transpose(1,2).reshape(b,d,h,w)).flatten(2).transpose(1,2)
        u=self.norm(x);state=None
        if self.mode=='attention':m=self.att(u,u,u,need_weights=False)[0]
        elif self.mode=='local':m=self.out(self.value(u))*self.read(u).sigmoid()
        else:
            # Soft addressing, independent value, learned admission. No gold identities or boxes.
            a=self.key(u).softmax(-1)
            if self.mode!='ungated':a=a*self.write(u).sigmoid()
            mass=a.sum(1)
            payload=self.value(u)
            state=a.transpose(1,2)@payload/(mass[...,None]+1.)
            q=self.query(u).softmax(-1)
            m=self.out(q@state)*self.read(u).sigmoid()
        x=x+m
        return x+self.mix(x),state

class Sight(nn.Module):
    def __init__(self,mode='relational',d=64,slots=32,depth=4,classes=20):
        super().__init__()
        channels=[3,24,32,48,d];stem=[]
        for a,b in zip(channels,channels[1:]):
            stem.extend([nn.Conv2d(a,b,3,stride=2,padding=1),nn.GroupNorm(8,b),nn.GELU()])
        self.stem=nn.Sequential(*stem)
        self.coord=nn.Linear(2,d)
        self.units=nn.ModuleList([SpatialUnit(d,slots,mode) for _ in range(depth)])
        self.norm=nn.LayerNorm(d)
        self.cls=nn.Linear(d,classes+1);self.box=nn.Linear(d,4)
    def encode(self,img):
        f=self.stem(img);b,d,h,w=f.shape
        yy,xx=torch.meshgrid(torch.linspace(0,1,h,device=f.device),torch.linspace(0,1,w,device=f.device),indexing='ij')
        pos=torch.stack([xx,yy],-1).reshape(1,h*w,2)
        x=f.flatten(2).transpose(1,2)+self.coord(pos)
        states=[]
        for unit in self.units:
            x,s=unit(x,h,w)
            if s is not None:states.append(s)
        return self.norm(x),pos,states
    def readout(self,x,pos):
        p=self.box(x)
        center=(pos+(p[...,:2].sigmoid()-.5)*.5).clamp(0,1)
        size=p[...,2:].sigmoid()
        boxes=torch.cat([(center-size/2).clamp(0,1),(center+size/2).clamp(0,1)],-1)
        return self.cls(x),boxes
    def forward(self,img):
        x,pos,states=self.encode(img)
        return self.readout(x,pos)
