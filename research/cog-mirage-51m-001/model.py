"""COG-MIRAGE-51M-001: capacity-matched multitask perception candidate.
Scaled SIGHT spatial workspace and COG-derived affine scan language skill.
This is an untrained engineering implementation, not the existing HH language checkpoint.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

D,S,DEPTH,FF=512,64,16,1614
TD,TD_DEPTH,TD_FF=384,8,1152
C,M,V=1203,32,258  # LVIS training classes; mask basis; bytes + BOS/EOS

class SpatialUnit(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.norm=nn.LayerNorm(D);self.norm2=nn.LayerNorm(D)
        self.local=nn.Conv2d(D,D,3,padding=1,groups=D)
        if mode=='relational':
            self.key=nn.Linear(D,S);self.query=nn.Linear(D,S)
            self.value=nn.Linear(D,D);self.out=nn.Linear(D,D)
            self.write=nn.Linear(D,1);self.read=nn.Linear(D,1)
            width=FF
        elif mode=='attention':
            self.att=nn.MultiheadAttention(D,8,batch_first=True)
            width=FF-round((4*D*D+4*D-(2*(D*D+D)+2*(D*S+S)+2*(D+1)))/(2*D+1))
        else:raise ValueError(mode)
        self.ff=nn.Sequential(nn.Linear(D,width),nn.GELU(),nn.Linear(width,D))
    def forward(self,x,h,w):
        b,n,d=x.shape
        x=x+self.local(x.transpose(1,2).reshape(b,d,h,w)).flatten(2).transpose(1,2)
        u=self.norm(x)
        if self.mode=='attention':
            m=self.att(u,u,u,need_weights=False)[0]
        else:
            a=self.key(u).softmax(-1)*self.write(u).sigmoid()
            memory=a.transpose(1,2)@self.value(u)/(1+a.sum(1)[...,None])
            m=self.out(self.query(u).softmax(-1)@memory)*self.read(u).sigmoid()
        x=x+m
        return x+self.ff(self.norm2(x))

def scan(z,a,state=None):
    """Associative affine prefix scan, chunked to bound intermediate storage."""
    if state is None:state=torch.zeros_like(z[:,0])
    ys=[]
    for zz,aa in zip(z.split(64,1),a.split(64,1)):
        A,C=aa,(1-aa)*zz
        j=1
        while j<zz.shape[1]:
            A,C=torch.cat((A[:,:j],A[:,j:]*A[:,:-j]),1),torch.cat((C[:,:j],C[:,j:]+A[:,j:]*C[:,:-j]),1)
            j*=2
        y=A*state[:,None]+C;state=y[:,-1];ys.append(y)
    return torch.cat(ys,1),state

class LanguageUnit(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(TD);self.norm2=nn.LayerNorm(TD)
        self.inp=nn.Linear(TD,2*TD);self.query=nn.Linear(TD,S);self.out=nn.Linear(TD,TD)
        self.ff=nn.Sequential(nn.Linear(TD,TD_FF),nn.GELU(),nn.Linear(TD_FF,TD))
    def forward(self,x,memory,state=None):
        u=self.norm(x);z,g=self.inp(u).chunk(2,-1)
        h,ss=scan(z.tanh(),.5+.49*g.sigmoid(),state)
        m=self.query(u).softmax(-1)@memory
        x=x+self.out(h+m)
        return x+self.ff(self.norm2(x)),ss

class LanguageSkill(nn.Module):
    """One shared native causal byte skill for scene, name, attribute and relation text.
    Image memory is cached; decoder state does not grow with generated length.
    """
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(V,TD);self.blocks=nn.ModuleList([LanguageUnit() for _ in range(TD_DEPTH)])
        self.norm=nn.LayerNorm(TD);self.region=nn.Linear(192,TD);self.context=nn.Linear(TD,TD)
    def forward(self,ids,memory,regions=None,state=None):
        x=self.emb(ids)+self.context(memory.mean(1))[:,None]
        if regions is not None:
            # One region, or two ordered regions for relationship descriptions.
            # Order weights are fixed; supplied regions must be predicted at inference.
            if regions.ndim!=3 or regions.shape[1] not in (1,2):raise ValueError('expected [B,1 or 2,192] region features')
            r=self.region(regions[:,0])
            if regions.shape[1]==2:r=r+.5*self.region(regions[:,1])
            x=x+r[:,None]
        states=[]
        for i,block in enumerate(self.blocks):
            x,st=block(x,memory,None if state is None else state[i]);states.append(st)
        return F.linear(self.norm(x),self.emb.weight),states

def stem_block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,stride=2,padding=1),nn.GroupNorm(8,b),nn.GELU())

class CogPerception(nn.Module):
    def __init__(self,mode='relational'):
        super().__init__()
        self.mode=mode;channels=[3,48,96,192,256,D]
        self.stem=nn.ModuleList([stem_block(a,b) for a,b in zip(channels,channels[1:])])
        self.coord=nn.Linear(2,D);self.norm=nn.LayerNorm(D)
        self.units=nn.ModuleList([SpatialUnit(mode) for _ in range(DEPTH)])
        self.lat8=nn.Conv2d(192,192,1);self.lat16=nn.Conv2d(256,192,1);self.lat32=nn.Conv2d(D,192,1)
        self.fuse16=nn.Conv2d(192,192,3,padding=1);self.fuse8=nn.Conv2d(192,192,3,padding=1)
        self.det_trunk=nn.Conv2d(192,192,3,padding=1)
        self.det=nn.Conv2d(192,C+1+4+M+1,1)
        self.mask_basis=nn.Conv2d(192,M,1)
        self.mem_key=nn.Linear(D,S);self.mem_value=nn.Linear(D,TD)
        self.language=LanguageSkill()
        self.ocr=nn.Sequential(nn.Linear(192,TD),nn.GELU(),nn.Linear(TD,2*TD),nn.GELU(),nn.Linear(2*TD,257))
    def visual_core(self,image):
        if image.ndim!=4 or image.shape[1]!=3 or image.shape[-2:]!=(512,512):raise ValueError('expected Bx3x512x512')
        z=image;features=[]
        for layer in self.stem:
            z=layer(z);features.append(z)
        fine,mid,coarse=features[2:];b,d,h,w=coarse.shape
        yy,xx=torch.meshgrid((torch.arange(h,device=z.device,dtype=z.dtype)+.5)/h,(torch.arange(w,device=z.device,dtype=z.dtype)+.5)/w,indexing='ij')
        pos=torch.stack([xx,yy],-1).reshape(1,h*w,2)
        x=coarse.flatten(2).transpose(1,2)+self.coord(pos)
        for u in self.units:x=u(x,h,w)
        x=self.norm(x)
        a=self.mem_key(x).softmax(-1);memory=a.transpose(1,2)@self.mem_value(x)/(1+a.sum(1)[...,None])
        return fine,mid,x.transpose(1,2).reshape(b,d,h,w),memory
    def encode_semantic(self,image):
        # Caption pretraining does not allocate or execute unused dense/mask heads.
        return self.visual_core(image)[-1]
    def encode(self,image):
        fine,mid,coarse,memory=self.visual_core(image)
        up=self.lat32(coarse)
        p16=F.gelu(self.fuse16(self.lat16(mid)+F.interpolate(up,size=mid.shape[-2:],mode='bilinear',align_corners=False)))
        p8=F.gelu(self.fuse8(self.lat8(fine)+F.interpolate(p16,size=fine.shape[-2:],mode='bilinear',align_corners=False)))
        return {'p8':p8,'p16':p16,'memory':memory}
    def dense(self,cache):
        """Shared spatial heads. Training adapters must map actual dataset class IDs."""
        results=[]
        for feat in (cache['p8'],cache['p16']):
            b,d,h,w=feat.shape
            raw=self.det(F.gelu(self.det_trunk(feat))).flatten(2).transpose(1,2)
            cls,obj,dist,coef,text=raw.split([C,1,4,M,1],-1)
            yy,xx=torch.meshgrid((torch.arange(h,device=feat.device,dtype=feat.dtype)+.5)/h,(torch.arange(w,device=feat.device,dtype=feat.dtype)+.5)/w,indexing='ij')
            pos=torch.stack([xx,yy],-1).reshape(1,h*w,2)
            dist=F.softplus(dist)*dist.new_tensor([3/w,3/h,3/w,3/h])
            box=torch.cat([pos-dist[...,:2],pos+dist[...,2:]],-1).clamp(0,1)
            results.append({'class_logits':cls,'objectness_logits':obj,'boxes':box,'mask_coefficients':coef,'textness_logits':text,'region_features':feat.flatten(2).transpose(1,2)})
        out={k:torch.cat([r[k] for r in results],1) for k in results[0]}
        out['mask_basis']=self.mask_basis(cache['p8'])
        return out
    def select(self,dense,k=64,text=False):
        """Annotation-free proposals; inference only. Scores/classes not trained yet."""
        from torchvision.ops import batched_nms,nms
        b,n,_=dense['boxes'].shape
        if text:
            scores=dense['textness_logits'].squeeze(-1).sigmoid();classes=torch.zeros_like(scores,dtype=torch.long)
        else:
            scores,classes=(dense['class_logits'].sigmoid()*dense['objectness_logits'].sigmoid()).sqrt().max(-1)
        chosen=[]
        for i in range(b):
            pre=scores[i].argsort(descending=True)[:min(n,1024)]
            keep=(nms(dense['boxes'][i,pre],scores[i,pre],.5) if text else batched_nms(dense['boxes'][i,pre],scores[i,pre],classes[i,pre],.5))[:k]
            idx=pre[keep]
            chosen.append({'indices':idx,'boxes':dense['boxes'][i,idx],'classes':classes[i,idx],'scores':scores[i,idx],'region_features':dense['region_features'][i,idx],'mask_coefficients':dense['mask_coefficients'][i,idx]})
        return chosen
    def masks(self,basis,coefficients):
        """Instance mask logits from selected regions, without per-pixel global attention."""
        return torch.einsum('bkm,bmhw->bkhw',coefficients,basis)
    def read_text(self,cache,boxes):
        """CTC logits from selected normalized boxes, [B,K,64,257].
        During supervised training true boxes may be used for OCR curriculum;
        end-to-end evaluation must use only predicted boxes.
        """
        feat=cache['p8'];b,k,_=boxes.shape
        if k==0:return feat.new_empty(b,0,64,257)
        yy,xx=torch.meshgrid((torch.arange(4,device=feat.device,dtype=feat.dtype)+.5)/4,(torch.arange(64,device=feat.device,dtype=feat.dtype)+.5)/64,indexing='ij')
        g=torch.stack([xx,yy],-1)[None,None]
        g=2*(boxes[:,:,None,None,:2]+g*(boxes[:,:,None,None,2:]-boxes[:,:,None,None,:2]))-1
        crop=F.grid_sample(feat,g.reshape(b,k*4,64,2),mode='bilinear',align_corners=False).reshape(b,192,k,4,64).mean(3).permute(0,2,3,1)
        return self.ocr(crop)
    def decode(self,cache,ids,regions=None,state=None):
        return self.language(ids,cache['memory'],regions,state)
    def forward(self,image):
        cache=self.encode(image)
        return self.dense(cache),cache

def parameter_report(model):
    groups={'stem':model.stem,'spatial_encoder':model.units,'coord':model.coord,'encoder_norm':model.norm,'lat8':model.lat8,'lat16':model.lat16,'lat32':model.lat32,'fuse16':model.fuse16,'fuse8':model.fuse8,'det_trunk':model.det_trunk,'det':model.det,'mask_basis':model.mask_basis,'memory_key':model.mem_key,'memory_value':model.mem_value,'ocr':model.ocr,'language':model.language}
    counts={k:sum(p.numel() for p in v.parameters()) for k,v in groups.items()}
    total=sum(p.numel() for p in model.parameters())
    assert sum(counts.values())==total
    return {'mode':model.mode,'total':total,'trainable':sum(p.numel() for p in model.parameters() if p.requires_grad),'components':counts}
