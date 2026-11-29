import json,itertools,math,time,argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from native_reference import delta
from run008 import Model,PERMS,SHIFTS,convert
R=Path(__file__).parent; C=4; D=37
p=np.random.default_rng(80081).permutation(len(PERMS));trp,tep=p[:18],p[18:];trs=np.array([i for i in range(9) if i not in [2,6]]);tes=np.array([2,6]);base=np.array(list(itertools.product(trp,trs))); order=np.random.default_rng(80082).permutation(len(base));train=base[order[25:]];comb=base[order[:25]]
SETS={'id':train,'combination':comb,'permutation':np.array(list(itertools.product(tep,trs))), 'geometry':np.array(list(itertools.product(trp,tes))),'both':np.array(list(itertools.product(tep,tes))),'larger':comb}

def make(rng,n,h,pool):
    ops=pool[rng.integers(len(pool),size=n)];x=rng.integers(C,size=(n,3,h,h),dtype=np.uint8);y=np.empty_like(x)
    for k,(perm,shift) in enumerate(ops):y[k]=PERMS[perm][np.roll(x[k],tuple(SHIFTS[shift]),axis=(-2,-1))]
    return x,y,ops

def prepare():
    rng=np.random.default_rng(88902); out={}
    for name,pool in SETS.items():
        x,y,ops=make(rng,1024,9 if name=='larger' else 5,pool);out.update({name+'_x':x,name+'_y':y,name+'_ops':ops})
    # out-of-family many-to-one and nonlinear color mixtures
    for name in ('many_to_one','nonlinear'):
        x=rng.integers(C,size=(1024,3,5,5),dtype=np.uint8);y=np.empty_like(x);ops=[]
        for i in range(len(x)):
            if name=='many_to_one':
                while True:
                    colors=rng.integers(C,size=C)
                    if len(set(colors)) in (2,3):break
                shift=int(rng.integers(9));y[i]=colors[np.roll(x[i],tuple(SHIFTS[shift]),axis=(-2,-1))];ops.append([*colors,shift])
            else:
                a,b=rng.choice(9,2,replace=False);y[i]=(np.roll(x[i],tuple(SHIFTS[a]),axis=(-2,-1))+np.roll(x[i],tuple(SHIFTS[b]),axis=(-2,-1)))%4;ops.append([a,b])
        out.update({name+'_x':x,name+'_y':y,name+'_ops':np.array(ops)})
    x,y,ops=out['combination_x'],out['combination_y'],out['combination_ops'];yc=np.empty_like(y);new=[]
    for i,op in enumerate(ops):
        opts=comb[(comb!=op).any(1)];perm,shift=opts[rng.integers(len(opts))];new.append([perm,shift]);yc[i]=PERMS[perm][np.roll(x[i],tuple(SHIFTS[shift]),axis=(-2,-1))]
    out.update(counter_y=yc,counter_ops=np.array(new));np.savez_compressed(R/'test008b.npz',**out)
    (R/'split_b.json').write_text(json.dumps({k:v.tolist() for k,v in {'train':train,'combination':comb,'train_perms':trp,'test_perms':tep,'train_shifts':trs,'test_shifts':tes}.items()},indent=2))

class Operator(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        if kind=='learned_delta':
            self.W=nn.Parameter(torch.zeros(D,D));self.g=nn.Parameter(torch.tensor(0.));self.scale=nn.Parameter(torch.tensor(math.log(15.)))
    def feat(self,x):
        z=Model.patch(x)-.25;z=torch.cat([z,torch.ones_like(z[...,:1])*.5],-1)
        if self.kind=='learned_delta':z=z+.15*z@self.W
        return F.normalize(z,dim=-1)
    def forward(self,x,y,q,cycles=4,zero=False):
        b,n,h,w=x.shape;k=self.feat(x.reshape(b*n,h,w)).reshape(b,n*h*w,D);qf=self.feat(q);v=F.one_hot(y.reshape(b,-1),C).float()-.25
        if self.kind=='ridge':
            mem=torch.linalg.solve(k.transpose(1,2)@k+.0001*torch.eye(D,device=k.device),k.transpose(1,2)@v)
        elif self.kind=='sum':mem=k.transpose(1,2)@v
        else:
            g=(2*self.g.sigmoid() if self.kind=='learned_delta' else k.new_tensor(1.0)).expand(b,k.shape[1]);mem=k.new_zeros(b,D,C)
            for i in range(cycles):_,mem=delta(k,v,k,g,mem)
        if zero:mem=torch.zeros_like(mem)
        z=qf@mem;scale=self.scale.exp().clamp(1,100) if self.kind=='learned_delta' else 15.
        return (z*scale).reshape(b,q.shape[1],q.shape[2],C)

@torch.no_grad()
def evaluate(m,cycles):
    m.eval();f=np.load(R/'test008b.npz');out={};pred={}
    for name in (*SETS,'many_to_one','nonlinear'):
        x,y=f[name+'_x'],f[name+'_y'];d=convert(x,y);start=time.perf_counter();pp=torch.cat([m(*[t[i:i+64] for t in d[:3]],cycles).argmax(-1) for i in range(0,len(x),64)]).numpy();dur=time.perf_counter()-start
        ok=pp==y[:,2];pred[name]=pp;out[name]={'correct':int(ok.all((1,2)).sum()),'n':len(x),'cells_correct':int(ok.sum()),'cells':ok.size,'seconds':dur}
    x,y=f['combination_x'],f['combination_y'];xx,yy,q,target=convert(x,y);yc=f['counter_y'];ct=convert(x,yc);orig=pred['combination'];changed=(yc[:,2]!=y[:,2]).any((1,2))
    for name,xi,yi,zero,tgt in [('zero',xx,yy,True,y[:,2]),('swap',xx.roll(1,0),yy.roll(1,0),False,y[:,2]),('counter',ct[0],ct[1],False,yc[:,2])]:
        pp=torch.cat([m(xi[i:i+64],yi[i:i+64],q[i:i+64],cycles,zero).argmax(-1) for i in range(0,len(x),64)]).numpy();pred[name]=pp;ok=pp==tgt;out[name]={'correct':int(ok.all((1,2)).sum()),'n':len(x),'cells_correct':int(ok.sum()),'cells':ok.size,'prediction_changed':int((pp!=orig).any((1,2)).sum())}
    out['counter_paired']={'changed_target':int(changed.sum()),'both_correct':int((changed&(orig==y[:,2]).all((1,2))&(pred['counter']==yc[:,2]).all((1,2))).sum())}
    return out,pred

def run(kind,seed):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(seed);rng=np.random.default_rng(seed);m=Operator(kind);logs=[];start=time.perf_counter()
    if kind=='learned_delta':
        opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001)
        for i in range(700):
            x,y,_=make(rng,64,5,train);d=convert(x,y);opt.zero_grad(set_to_none=True);z=m(*d[:3],4);loss=F.cross_entropy(z.reshape(-1,C),d[3].reshape(-1));loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
            if (i+1)%100==0:
                rec={'step':i+1,'loss':float(loss.detach()),'exact_batch':float((z.argmax(-1)==d[3]).all((1,2)).float().mean()),'seconds':time.perf_counter()-start};logs.append(rec);print(kind,seed,rec,flush=True)
    dur=time.perf_counter()-start;tag=f'b_{kind}_{seed}';torch.save(m.state_dict(),R/f'{tag}.pt');res={};pred={}
    for cycles in ([1,4,16] if 'delta' in kind else [1]):
        a,b=evaluate(m,cycles);res[str(cycles)]=a;pred.update({f'{cycles}_{k}':v for k,v in b.items()});print(tag,cycles,{k:v['correct'] for k,v in a.items() if 'correct' in v},flush=True)
    np.savez_compressed(R/f'{tag}_pred.npz',**pred);(R/f'{tag}.json').write_text(json.dumps({'kind':kind,'seed':seed,'parameters':sum(p.numel() for p in m.parameters()),'episodes':44800 if kind=='learned_delta' else 0,'train_seconds':dur,'logs':logs,'test':res},indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--prepare',action='store_true');a.add_argument('--kind',choices=['ridge','sum','delta','learned_delta']);a.add_argument('--seed',type=int,default=0);args=a.parse_args();prepare() if args.prepare else run(args.kind,args.seed)
