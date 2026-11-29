import itertools, json, time, argparse, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from native_reference import delta
R=Path(__file__).parent
C=4; D=48
PERMS=np.array(list(itertools.permutations(range(C))),dtype=np.uint8)
SHIFTS=np.array(list(itertools.product(range(-1,2),repeat=2)),dtype=np.int64)
srng=np.random.default_rng(80080)
p=srng.permutation(len(PERMS));s=np.array([i for i in range(9) if i not in [0,8]]) # retain center and all single-axis offsets
trp,tep=p[:18],p[18:]; trs,tes=s,np.array([0,8])
base=np.array(list(itertools.product(trp,trs)))
order=srng.permutation(len(base)); train=base[order[25:]]; comb=base[order[:25]]
SETS={'id':train,'combination':comb,'permutation':np.array(list(itertools.product(tep,trs))), 'geometry':np.array(list(itertools.product(trp,tes))),'both':np.array(list(itertools.product(tep,tes))),'larger':comb}
SEEDS=[8101,8102,8103]

def make(rng,n,h,pool):
    ops=pool[rng.integers(len(pool),size=n)]; x=rng.integers(C,size=(n,3,h,h),dtype=np.uint8)
    y=np.empty_like(x)
    for k,(perm,shift) in enumerate(ops):
        y[k]=PERMS[perm][np.roll(x[k],tuple(SHIFTS[shift]),axis=(-2,-1))]
    return x,y,ops

def convert(x,y):
    inp=torch.from_numpy(x.astype(np.int64));out=torch.from_numpy(y.astype(np.int64));
    return inp[:,:2],out[:,:2],inp[:,2],out[:,2]

class Model(nn.Module):
    def __init__(self,kind,w):
        super().__init__();self.kind=kind;self.w=w
        self.enc=nn.Sequential(nn.Linear(9*C+C,D),nn.GELU(),nn.Linear(D,D),nn.LayerNorm(D))
        if kind in ('delta','sum'):
            self.k=nn.Linear(D,w);self.v=nn.Linear(D,w);self.g=nn.Linear(D,1);self.proj=nn.Sequential(nn.Linear(w*w,D),nn.GELU(),nn.LayerNorm(D))
        elif kind=='gru':
            self.gru=nn.GRU(D,w,batch_first=True);self.proj=nn.Sequential(nn.Linear(w,D),nn.GELU(),nn.LayerNorm(D))
        elif kind=='attention':
            self.query=nn.Parameter(torch.randn(w,D)*.1);self.attn=nn.MultiheadAttention(D,4,batch_first=True);self.proj=nn.Sequential(nn.Linear(w*D,D),nn.GELU(),nn.LayerNorm(D))
        self.head=nn.Sequential(nn.Linear(D,96),nn.GELU(),nn.Linear(96,9*C*C))
    @staticmethod
    def patch(x):
        a=F.one_hot(x,C).float().permute(0,3,1,2)
        return F.unfold(F.pad(a,(1,1,1,1),mode='circular'),3).transpose(1,2)
    def forward(self,x,y,q,mode='normal'):
        b,n,h,w=x.shape
        a=self.patch(x.reshape(b*n,h,w));z=F.one_hot(y.reshape(b*n,h*w),C).float()
        t=self.enc(torch.cat([a,z],-1)).reshape(b,n*h*w,D)
        if self.kind in ('delta','sum'):
            k=F.normalize(self.k(t),dim=-1);v=self.v(t).tanh();g=self.g(t).sigmoid()
            if self.kind=='delta':
                _,mem=delta(k,v,k,g.squeeze(-1),t.new_zeros(b,self.w,self.w))
            else:mem=k.transpose(1,2)@(g*v)/t.shape[1]*8
            ctx=self.proj(mem.flatten(1))
        elif self.kind=='gru':ctx=self.proj(self.gru(t)[1][-1])
        else:
            q0=self.query[None].expand(b,-1,-1);ctx=self.proj(self.attn(q0,t,t,need_weights=False)[0].flatten(1))
        if mode=='zero':ctx=torch.zeros_like(ctx)
        ker=self.head(ctx).reshape(b,9*C,C)
        return (self.patch(q)@ker).reshape(b,q.shape[1],q.shape[2],C)

def count(m):return sum(p.numel() for p in m.parameters() if p.requires_grad)
WIDTH={'delta':16,'sum':16,'gru':44,'attention':2}

def prepare():
    out={}; rng=np.random.default_rng(88901)
    for name,pool in SETS.items():
        x,y,ops=make(rng,1024,9 if name=='larger' else 5,pool)
        out.update({name+'_x':x,name+'_y':y,name+'_ops':ops})
    # paired counterfactual: identical raw inputs/query but different randomly sampled held-out operators
    x,y,ops=out['combination_x'],out['combination_y'],out['combination_ops']; new=ops.copy()
    for i in range(len(ops)):
        opts=comb[(comb!=ops[i]).any(1)];new[i]=opts[rng.integers(len(opts))]
    yc=np.empty_like(y)
    for i,(perm,shift) in enumerate(new):yc[i]=PERMS[perm][np.roll(x[i],tuple(SHIFTS[shift]),axis=(-2,-1))]
    out.update(counter_y=yc,counter_ops=new)
    np.savez_compressed(R/'test008.npz',**out)
    (R/'split.json').write_text(json.dumps({k:v.tolist() for k,v in {'train':train,'combination':comb,'train_perms':trp,'test_perms':tep,'train_shifts':trs,'test_shifts':tes}.items()},indent=2))
    print({k:count(Model(k,w)) for k,w in WIDTH.items()})

@torch.no_grad()
def evaluate(m):
    m.eval(); f=np.load(R/'test008.npz');summary={};pred={}
    for name in SETS:
        x,y=f[name+'_x'],f[name+'_y']; inp=convert(x,y)
        start=time.perf_counter(); pp=torch.cat([m(*[t[i:i+64] for t in inp[:3]]).argmax(-1) for i in range(0,len(x),64)]).numpy(); duration=time.perf_counter()-start
        pred[name]=pp;ok=(pp==y[:,2]);summary[name]={'correct':int(ok.all((1,2)).sum()),'n':len(x),'cells_correct':int(ok.sum()),'cells':ok.size,'seconds':duration}
    x,y=f['combination_x'],f['combination_y']; xx,yy,q,target=convert(x,y); yc=f['counter_y']; ct=convert(x,yc); changed=(yc[:,2]!=y[:,2]).any((1,2)); orig=pred['combination'];
    for name,xi,yi,mode,tgt in [('zero',xx,yy,'zero',y[:,2]),('swap',xx.roll(1,0),yy.roll(1,0),'normal',y[:,2]),('counter',ct[0],ct[1],'normal',yc[:,2])]:
        pp=torch.cat([m(xi[i:i+64],yi[i:i+64],q[i:i+64],mode).argmax(-1) for i in range(0,len(x),64)]).numpy();pred[name]=pp;ok=pp==tgt; summary[name]={'correct':int(ok.all((1,2)).sum()),'n':len(x),'cells_correct':int(ok.sum()),'cells':ok.size,'prediction_changed':int((pp!=orig).any((1,2)).sum())}
    summary['counter_paired']={'changed_target':int(changed.sum()),'both_correct':int((changed&(orig==y[:,2]).all((1,2))&(pred['counter']==yc[:,2]).all((1,2))).sum())}
    return summary,pred

def run(kind,seed,steps):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    m=Model(kind,WIDTH[kind]);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001);logs=[];start=time.perf_counter()
    for i in range(steps):
        x,y,_=make(rng,64,5,train);d=convert(x,y);opt.zero_grad(set_to_none=True);z=m(*d[:3]);loss=F.cross_entropy(z.reshape(-1,C),d[3].reshape(-1));loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
        if (i+1)%100==0 or i+1==steps:
            rec={'step':i+1,'loss':float(loss.detach()),'exact_batch':float((z.argmax(-1)==d[3]).all((1,2)).float().mean()),'seconds':time.perf_counter()-start};logs.append(rec);print(kind,seed,rec,flush=True)
    secs=time.perf_counter()-start;tag=f'{kind}_{seed}';torch.save(m.state_dict(),R/f'{tag}.pt');res,preds=evaluate(m);np.savez_compressed(R/f'{tag}_pred.npz',**preds)
    record={'kind':kind,'seed':seed,'parameters':count(m),'steps':steps,'episodes':steps*64,'training_seconds':secs,'log':logs,'test':res};(R/f'{tag}.json').write_text(json.dumps(record,indent=2));print(tag,res,flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--prepare',action='store_true');a.add_argument('--kind',choices=WIDTH);a.add_argument('--seed',type=int);a.add_argument('--steps',type=int,default=700);args=a.parse_args();prepare() if args.prepare else run(args.kind,args.seed,args.steps)
