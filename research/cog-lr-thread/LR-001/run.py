import os,sys,time,json,hashlib,copy,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from model import NativeLM,count
from model import D

torch.set_num_threads(int(os.getenv('THREADS','2')))
torch.set_num_interop_threads(1)
ROOT=Path(__file__).parent
EXPECTED={'model.py':'eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8','models/HH/model.safetensors':'4d532cb33b48166e57043ea22b1f799387da025d2a9be209d6083d7e5be0156e','models/U/model.safetensors':'a2b1d4f887e3a7420730bbd72385258f3d47ee7cf324950895399fed25bac430'}
for f,h in EXPECTED.items(): assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
# Random Hamiltonian cycles, no short-loop shortcut; fixed episode lengths.
def episodes(rng,b,hop=None):
    x=[];y=[];ks=[]
    for i in range(b):
        p=rng.permutation(8); mapping=np.empty(8,dtype=int); mapping[p]=np.roll(p,-1)
        order=rng.permutation(8); q=int(rng.integers(8)); k=int(rng.integers(1,4)) if hop is None else hop
        seq=[ord('^')]
        for j in order: seq.extend([65+j,62,65+mapping[j],59])
        seq.extend([63,65+q,48+k,61]); a=q
        for _ in range(k): a=mapping[a]
        x.append(seq);y.append(a+65);ks.append(k)
    return torch.tensor(x),torch.tensor(y),torch.tensor(ks)

def leaves(obj):
    if isinstance(obj,torch.Tensor):return [obj]
    return [t for a in obj for t in leaves(a)]

class NativeLR(nn.Module):
    def __init__(self,kind):
        super().__init__(); self.m=NativeLM(kind); self.kind=kind
        if kind in ['HH','U']: self.m.load_state_dict(load_file(str(ROOT/f'models/{kind}/model.safetensors')),strict=True)
    def forward(self,x,r=0,audit=False):
        logits,state,h=self.m(x,features=True); h=h[:,-1:]; out=logits[:,-1]
        old=[t.clone() for t in leaves(state)] if audit else None
        # Reuse actual 5-input Local trunk; four most recent observed embeddings are fixed,
        # current latent replaces current-token embedding. No token is generated or appended.
        ctx=self.m.core.emb(x[:,-5:-1]).flatten(1)[:,None]
        for _ in range(r):
            loc=self.m.local; q=loc.trunk(torch.cat([ctx,h],-1)); k=loc.key(q); v=loc.val(q); ty=loc.typ(q); ax=(ty,loc.keyhead(k),loc.valhead(v))
            p=ty.softmax(-1); h=h+loc.out(torch.cat([k*p[...,1:].sum(-1,keepdim=True),v*p[...,1:2]],-1))
            for i,l in enumerate(self.m.core.blocks):
                side=None
                if self.m.with_side: side,_=self.m.sides[i](h,state[2][i])
                # The same protected source is read every iteration; discarded updates are ephemeral.
                if self.m.kinds[i]=='H': h,_=l(h,ax,self.m.payload_map[i],state[0][i],side)
                else: h,_=l(h,state[0][i],side)
            h=self.m.core.norm(h);out=F.linear(h[:,0],self.m.core.emb.weight)
        if audit: assert all(torch.equal(a,b) for a,b in zip(old,leaves(state)))
        return out

class GRUControl(nn.Module):
    def __init__(self):
        super().__init__(); self.emb=nn.Embedding(256,128);self.gru=nn.GRU(128,492,batch_first=True);self.proj=nn.Linear(492,256)
    def forward(self,x,r=0,audit=False):
        z,h=self.gru(self.emb(x));return self.proj(h[-1])

@torch.no_grad()
def evaluate(m,depths,evaln=256):
    m.eval();res=[]
    for r in depths:
        for hop in range(1,6):
            rng=np.random.default_rng(773000+hop);ok=full=zero=zero_full=cf_ok=cf_changed=cf_n=0;loss=0.;elapsed=0.
            for i in range(0,evaln,32):
                x,y,k=episodes(rng,min(32,evaln-i),hop);t=time.perf_counter();p=m(x,r,audit=True);elapsed+=time.perf_counter()-t
                z=m(x[:,-5:],r,audit=True)
                c=x.clone(); i1=3; i2=7; c[:,i1],c[:,i2]=x[:,i2].clone(),x[:,i1].clone()
                cmap=torch.zeros((len(x),8),dtype=torch.long); cmap.scatter_(1,c[:,1:33:4]-65,c[:,3:33:4]-65)
                cy=c[:,-3]-65
                for _ in range(hop): cy=cmap.gather(1,cy[:,None])[:,0]
                cy=cy+65; changed=cy!=y; cp=m(c,r,audit=True); ca=cp[:,65:73].argmax(-1)+65
                cf_ok+=int(((ca==cy)&changed).sum()); cf_changed+=int(((ca!=p[:,65:73].argmax(-1)+65)&changed).sum()); cf_n+=int(changed.sum())
                ok+=int((p[:,65:73].argmax(-1)+65==y).sum());full+=int((p.argmax(-1)==y).sum());zero+=int((z[:,65:73].argmax(-1)+65==y).sum());zero_full+=int((z.argmax(-1)==y).sum());loss+=float(F.cross_entropy(p,y,reduction='sum'))
            res.append(dict(depth=r,hop=hop,n=evaln,correct=ok,full_correct=full,query_only=zero,query_only_full=zero_full,cf_changed_targets=cf_n,cf_correct_changed=cf_ok,cf_answer_changed=cf_changed,loss=loss/evaln,ms_per_episode=1000*elapsed/evaln))
    return res

def main():
    kind=sys.argv[1]; r=int(sys.argv[2]);steps=int(sys.argv[3]) if len(sys.argv)>3 else 128
    torch.manual_seed(4471); rng=np.random.default_rng(4471)
    m=GRUControl() if kind=='GRU' else NativeLR(kind)
    opt=torch.optim.AdamW(m.parameters(),lr=.0006,weight_decay=.01)
    tag=f'{kind}_r{r}'; out=ROOT/f'{tag}.json'; start=time.perf_counter();log=[]
    # pretrain state on same heldout graph split, no training signal.
    initial=evaluate(m,[0],128)
    m.train()
    for s in range(steps):
        x,y,k=episodes(rng,16); opt.zero_grad(set_to_none=True);p=m(x,r);loss=F.cross_entropy(p,y);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.0));opt.step()
        if (s+1)%16==0 or s==0:
            record=dict(step=s+1,loss=float(loss.detach()),correct=int((p.detach().argmax(-1)==y).sum()),grad=gn,elapsed_s=time.perf_counter()-start);log.append(record);print(tag,record,flush=True)
    train_seconds=time.perf_counter()-start
    depths=[0,1,2,4,8] if kind in ['HH','U'] else [0]
    final=evaluate(m,depths,256)
    result=dict(arm=kind,train_depth=r,seed=4471,parent_seed=9001 if kind in ['HH','U'] else None,params=count(m),steps=steps,episodes=steps*16,train_seconds=train_seconds,initial=initial,final=final,train_log=log,source_sha256=EXPECTED['model.py'])
    out.write_text(json.dumps(result,indent=2));torch.save(m.state_dict(),ROOT/f'{tag}.pt');print(tag,'COMPLETE',flush=True)
if __name__=='__main__':main()
