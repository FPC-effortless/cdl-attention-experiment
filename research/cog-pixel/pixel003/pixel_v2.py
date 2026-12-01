"""Pixel interface to unmodified REPAIR-009. Research candidate, not a release."""
import torch
from torch import nn
from torch.nn import functional as F
from repair009 import D, NativeLM, Local, count
ARMS=('HH','U','UA','AU','A0','HHconv','Uconv','UAconv','GRU')
def coordinates(size,traversal):
    return [(y,x) for y in range(size) for x in (range(size-1,-1,-1) if traversal=='snake' and y%2 else range(size))]
def caption_ids(caption,length=96):
    b=list(caption.encode('utf-8')[:length]) or [32]
    return b+[256]*(length-len(b))
class GRUBlock(nn.Module):
    def __init__(self,ff):
        super().__init__(); self.norm=nn.LayerNorm(D); self.gru=nn.GRU(D,D,batch_first=True); self.norm2=nn.LayerNorm(D); self.ff=nn.Sequential(nn.Linear(D,ff),nn.GELU(),nn.Linear(ff,D))
    def forward(self,h,state=None):
        y,s=self.gru(self.norm(h),state); h=h+y
        return h+self.ff(self.norm2(h)),s
class PixelCOG(nn.Module):
    def __init__(self,arm,ff=1024,colors=4096,size=16,traversal='raster',variant='mean_factor'):
        super().__init__()
        if arm not in ARMS or traversal not in ('raster','snake'): raise ValueError('invalid arm/traversal')
        self.arm=arm; self.colors=colors; self.size=size; self.bos=colors; self.traversal=traversal; self.conv=arm.endswith('conv'); kind=arm.removesuffix('conv')
        self.caption_emb=nn.Embedding(257,64,padding_idx=256); self.variant=variant; self.caption_pos=nn.Embedding(48,64); self.caption_projection=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Linear(128,D)); self.xpos=nn.Embedding(size,D); self.ypos=nn.Embedding(size,D)
        coords=coordinates(size,traversal); ids={p:i for i,p in enumerate(coords)}
        self.register_buffer('coords',torch.tensor(coords),persistent=False)
        neighbors=[]
        for i,(y,x) in enumerate(coords):
            near=[(y-1,x),(y,x-1),(y,x+1),(y-1,x-1),(y-1,x+1)]
            neighbors.append([ids[p]+1 if p in ids and ids[p]<i else 0 for p in near])
        self.register_buffer('neighbors',torch.tensor(neighbors),persistent=False)
        self.emb=nn.Embedding(colors+1,D); nn.init.normal_(self.emb.weight,std=.02)
        if kind=='GRU':
            self.backbone=None; self.local=Local(); self.blocks=nn.ModuleList([GRUBlock(ff),GRUBlock(ff)]); self.norm=nn.LayerNorm(D)
        else:
            self.backbone=NativeLM(kind,ff=(ff,ff)); self.backbone.core.emb=nn.Identity()
            if hasattr(self.backbone,'payload_probe'): del self.backbone.payload_probe
        if variant=='mean_factor': self.occupancy=nn.Linear(D,1)
        if self.conv: self.spatial=nn.Sequential(nn.Linear(5*D,D),nn.GELU(),nn.Linear(D,D))
    def encode_caption(self,caption):
        mask=(caption!=256).unsqueeze(-1); p=torch.arange(caption.size(1),device=caption.device)
        z=self.caption_projection(self.caption_emb(caption)+self.caption_pos(p))
        return (z*mask).sum(1)/mask.sum(1).clamp_min(1)
    def forward(self,x,caption=None,state=None,carry=False,cond=None):
        # Shifted target input BOS,p0,p1,...; output t predicts p_t.
        offset=0 if state is None else state['offset']; end=offset+x.size(1)
        if end>self.size**2: raise ValueError('sequence exceeds canvas')
        if cond is None:
            if caption is None: raise ValueError('caption or cached conditioning required')
            cond=self.encode_caption(caption)
        m=self.backbone; local=self.local if m is None else m.local; last=None if state is None else state['last']
        h,last,ax=local(x,self.emb,last); pos=self.coords[offset:end]; h=h+self.xpos(pos[:,1])+self.ypos(pos[:,0])+cond[:,None]
        history=None
        if self.conv:
            history=x if state is None else torch.cat((state['history'],x),1); index=self.neighbors[offset:end]; near=self.emb(history[:,index]); h=h+self.spatial(near.flatten(-2))
        ss=[]; sd=[]; blocks=self.blocks if m is None else m.core.blocks
        for i,l in enumerate(blocks):
            st=None if state is None else state['ss'][i]; extra=None
            if m is not None and m.with_side:
                extra,side=m.sides[i](h,None if state is None else state['sd'][i]); sd.append(side)
            if m is None: h,s=l(h,st)
            elif m.kinds[i]=='H': h,s=l(h,ax,m.payload_map[i],st,extra)
            else: h,s=l(h,st,extra)
            ss.append(s)
        h=(self.norm if m is None else m.core.norm)(h)
        if self.variant=='mean_factor':
            o=self.occupancy(h); z=F.linear(h,self.emb.weight[1:self.colors]); logits=torch.cat([F.logsigmoid(-o),F.logsigmoid(o)+F.log_softmax(z,dim=-1)],-1)
        else: logits=F.linear(h,self.emb.weight[:self.colors])
        new={'offset':end,'last':last,'ss':ss,'sd':sd,'history':history}
        return (logits,new) if carry else logits
    @torch.inference_mode()
    def generate(self,caption,temperature=1.,generator=None):
        if temperature<=0: raise ValueError('temperature must be positive')
        if self.training: raise RuntimeError('call eval() before generating')
        c=self.encode_caption(caption); x=torch.full((len(caption),1),self.bos,device=caption.device,dtype=torch.long); state=None; pixels=[]
        for _ in range(self.size**2):
            z,state=self(x,cond=c,state=state,carry=True); x=torch.multinomial((z[:,-1]/temperature).softmax(-1),1,generator=generator); pixels.append(x)
        seq=torch.cat(pixels,1); out=torch.empty_like(seq); pos=self.coords[:,0]*self.size+self.coords[:,1]; out[:,pos]=seq
        return out.reshape(len(caption),self.size,self.size)
def match_parameters(arm,target=1_700_000,colors=4096,size=16,traversal='raster',variant='mean_factor'):
    base=count(PixelCOG(arm,ff=1,colors=colors,size=size,traversal=traversal,variant=variant)); slope=2*(2*D+1); ff=max(1,1+round((target-base)/slope)); m=PixelCOG(arm,ff=ff,colors=colors,size=size,traversal=traversal,variant=variant)
    return m,ff,count(m)
