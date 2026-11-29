import os,sys,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from model import NativeLM,count
ROOT=Path(__file__).parent; PARENT=ROOT.parent/'cog_lr_001'
torch.set_num_threads(int(os.getenv('THREADS','2')));torch.set_num_interop_threads(1)
EXPECTED={'model.py':'eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8','models/HH/model.safetensors':'4d532cb33b48166e57043ea22b1f799387da025d2a9be209d6083d7e5be0156e','models/U/model.safetensors':'a2b1d4f887e3a7420730bbd72385258f3d47ee7cf324950895399fed25bac430'}
for p,h in EXPECTED.items():assert hashlib.sha256((PARENT/p).read_bytes()).hexdigest()==h
assert hashlib.sha256((ROOT/'model.py').read_bytes()).hexdigest()==EXPECTED['model.py']
def episodes(rng,n,hop=1):
    xs=[];maps=[];ys=[];qs=[]
    for _ in range(n):
        p=rng.permutation(8);m=np.empty(8,dtype=int);m[p]=np.roll(p,-1);order=rng.permutation(8);q=int(rng.integers(8));x=[94]
        for j in order:x.extend([65+j,62,65+m[j],59])
        x.extend([63,65+q,48+hop,61]);y=q
        for _ in range(hop):y=m[y]
        xs.append(x);maps.append(m);ys.append(y);qs.append(q)
    return tuple(torch.tensor(np.array(z),dtype=torch.long) for z in (xs,maps,ys,qs))
class GRUControl(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(256,128);self.gru=nn.GRU(128,492,batch_first=True);self.proj=nn.Linear(492,256)
    def forward(self,x):return self.proj(self.gru(self.emb(x))[1][-1])
def make(kind):
    if kind=='GRU':return GRUControl()
    m=NativeLM(kind)
    if kind in ('HH','U'):m.load_state_dict(load_file(str(PARENT/f'models/{kind}/model.safetensors')),strict=True)
    return m
def native(m,x):
    h,last,ax=m.local(x,m.core.emb);ss=[]
    for i,l in enumerate(m.core.blocks):
        extra=None
        if m.with_side:extra,_=m.sides[i](h)
        h,s=l(h,ax,m.payload_map[i],None,extra);ss.append(s)
    return F.linear(m.core.norm(h[:,-1]),m.core.emb.weight),ax,ss
def labels(x):
    typ=torch.zeros_like(x);typ[:,4:33:4]=1;typ[:,-1]=2
    key=torch.full_like(x,-100);key[:,4:33:4]=x[:,1:33:4]-65;key[:,-1]=x[:,-3]-65
    val=torch.full_like(x,-100);val[:,4:33:4]=x[:,3:33:4]-65
    return typ,key,val
def ce(p,t):return F.cross_entropy(p.flatten(0,-2),t.flatten())
def train(kind,arm,steps=320):
    torch.manual_seed(4821);rng=np.random.default_rng(4821);m=make(kind);opt=torch.optim.AdamW(m.parameters(),lr=.0006,weight_decay=.01);t=time.perf_counter();log=[]
    for step in range(steps):
        x,mp,y,q=episodes(rng,32);opt.zero_grad(set_to_none=True)
        if kind in ('HH','U'):
            out,ax,states=native(m,x);ty,ky,vy=labels(x)
            aux=ce(ax[0],ty)+ce(ax[1],ky)+ce(ax[2],vy)
            mem=sum(ce(m.payload_probe[i](s[1][:,:8]),mp) for i,s in enumerate(states))/len(states)
        else:
            out=m(x);out=out[:,-1] if kind=='A0' else out;aux=mem=out.new_zeros(())
        answer=F.cross_entropy(out,y+65);loss=answer+(aux+mem if arm=='aux' else 0)
        loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.));opt.step()
        if (step+1)%40==0 or step==0:
            r=dict(step=step+1,answer_loss=float(answer.detach()),routing_loss=float(aux.detach()),slot_loss=float(mem.detach()),correct=int((out.argmax(-1)==y+65).sum()),gradient_norm=gn,seconds=time.perf_counter()-t);log.append(r);print(kind,arm,r,flush=True)
    tag=kind+'_'+arm;torch.save(m.state_dict(),ROOT/(tag+'.pt'));(ROOT/(tag+'_train.json')).write_text(json.dumps(dict(kind=kind,arm=arm,steps=steps,episodes=steps*32,params=count(m),seconds=time.perf_counter()-t,seed=4821,log=log),indent=2))
def typed(m,ax,ss,depths,zero=False):
    slot=ss[0][1][:,:8];original=slot.clone();slot=torch.zeros_like(slot) if zero else slot
    q=ax[1][:,-1].argmax(-1);out={0:q};i=torch.arange(len(q))
    for r in range(1,max(depths)+1):
        q=m.payload_probe[0](slot[i,q]).argmax(-1);out[r]=q
    assert torch.equal(original,ss[0][1][:,:8]);return out
def counterfactual(x,hop):
    c=x.clone();c[:,3],c[:,7]=x[:,7].clone(),x[:,3].clone();mp=torch.empty((len(x),8),dtype=torch.long);mp.scatter_(1,c[:,1:33:4]-65,c[:,3:33:4]-65);y=c[:,-3]-65
    for _ in range(hop):y=mp.gather(1,y[:,None])[:,0]
    return c,y
@torch.no_grad()
def evaluate(kind,arm,n=512):
    m=make(kind);m.load_state_dict(torch.load(ROOT/(kind+'_'+arm+'.pt'),weights_only=True),strict=True);m.eval();rows=[];summ=[];t=time.perf_counter()
    for hop in range(1,8):
        rng=np.random.default_rng(2026112900+hop);shuf=np.random.default_rng(2026112908+hop);hr=[]
        for off in range(0,n,64):
            x,mp,y,q=episodes(rng,min(64,n-off),hop);cf,cy=counterfactual(x,hop);perm=torch.tensor(shuf.permutation(8));xs=x.clone();xs[:,1:33]=x[:,1:33].reshape(len(x),8,4)[:,perm].reshape(len(x),32)
            if kind in ('HH','U'):
                out,ax,ss=native(m,x);z,za,zs=native(m,x[:,-5:]);c,ca,cs=native(m,cf);_,sa,st=native(m,xs);pred=typed(m,ax,ss,[0,1,hop,hop+1]);zp=typed(m,za,zs,[hop]);zero=typed(m,ax,ss,[hop],True);cp=typed(m,ca,cs,[hop]);sp=typed(m,sa,st,[hop]);ty,ky,vy=labels(x);route=(ax[0].argmax(-1)==ty).all(-1);key=(ax[1].argmax(-1)==ky)|(ky==-100);val=(ax[2].argmax(-1)==vy)|(vy==-100);mem=[m.payload_probe[j](s[1][:,:8]).argmax(-1) for j,s in enumerate(ss)]
                extra=dict(typed=pred[hop],typed1=pred[1],typed0=pred[0],typed_wrong=pred[hop+1],typed_zero=zero[hop],typed_query=zp[hop],typed_cf=cp[hop],typed_shuffle=sp[hop],role_exact=route,key_exact=key.all(-1),value_exact=val.all(-1),bank0_cells=(mem[0]==mp).sum(-1),bank1_cells=(mem[1]==mp).sum(-1),bank0_exact=(mem[0]==mp).all(-1),bank1_exact=(mem[1]==mp).all(-1))
            else:
                def f(a):
                    z=m(a);return z[:,-1] if kind=='A0' else z
                out=f(x);z=f(x[:,-5:]);c=f(cf);extra={}
            oracle=q
            for _ in range(hop):oracle=mp.gather(1,oracle[:,None])[:,0]
            assert torch.equal(oracle,y)
            d=dict(target=y,cf_target=cy,query=q,direct=out.argmax(-1)-65,direct8=out[:,65:73].argmax(-1),direct_query=z.argmax(-1)-65,direct_cf=c.argmax(-1)-65,**extra)
            for j in range(len(x)):hr.append({'hop':hop,'episode':off+j,**{k:int(v[j]) for k,v in d.items()}})
        s={'hop':hop,'n':len(hr)}
        for k in ('direct','direct8','direct_query','typed','typed1','typed0','typed_wrong','typed_zero','typed_query','typed_shuffle'):
            if k in hr[0]:s[k]=sum(a[k]==a['target'] for a in hr)
        for k in ('role_exact','key_exact','value_exact','bank0_cells','bank1_cells','bank0_exact','bank1_exact'):
            if k in hr[0]:s[k]=sum(a[k] for a in hr)
        cfrows=[a for a in hr if a['target']!=a['cf_target']];s['cf_changed_n']=len(cfrows)
        for k in ('direct','typed'):
            if k in hr[0]:s[k+'_cf_correct']=sum(a[k+'_cf']==a['cf_target'] for a in cfrows);s[k+'_cf_changed']=sum(a[k+'_cf']!=a[k] for a in cfrows);s[k+'_cf_pair_correct']=sum(a[k+'_cf']==a['cf_target'] and a[k]==a['target'] for a in cfrows)
        rows.extend(hr);summ.append(s);print(kind,arm,s,flush=True)
    tag=kind+'_'+arm;(ROOT/(tag+'_eval.json')).write_text(json.dumps(dict(kind=kind,arm=arm,n=n,seconds=time.perf_counter()-t,summary=summ),indent=2));(ROOT/(tag+'_predictions.json')).write_text(json.dumps(rows))
if __name__=='__main__':
    mode,kind,arm=sys.argv[1:4];(train if mode=='train' else evaluate)(kind,arm,*[int(x) for x in sys.argv[4:]])
