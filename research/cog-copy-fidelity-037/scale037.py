"""Matched continuations of the original retrieval checkpoint. Inputs are generator symbols throughout."""
from pathlib import Path
import argparse,os,sys,itertools,json,hashlib
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
root=Path(os.environ.get('COG_SCALE_DIR','/tmp/cog037'));sys.path.insert(0,str(root))
import torch,numpy as np,data
from torch import nn
from torch.nn import functional as F
from scaled_models import build
S=(9503,9517,9533);paths={9503:'h9503',9517:'ck',9533:'h9533'}
def write(name,obj):(P/name).write_text(json.dumps(obj,separators=(',',':')))
def expand(old,nout,nin):
    new=nn.Linear(nin,nout,bias=old.bias is not None)
    with torch.no_grad():
        new.weight.mul_(.05);new.weight[:old.out_features,:old.in_features].copy_(old.weight)
        if old.bias is not None:new.bias.zero_();new.bias[:old.out_features].copy_(old.bias)
        if nin>old.in_features:new.weight[:,old.in_features:].zero_()
    return new
def model(seed,rank,payload):
    folder=root/paths[seed];ck=torch.load(folder/'checkpoint.pt',weights_only=True,map_location='cpu');m,_=build(96,'HH',seed);m.load_state_dict(ck['weights'])
    if (rank,payload)!=(24,8):
        torch.manual_seed(seed+37000)
        for l in m.parent.core.blocks:
            orig=type(l).forward
            from inspect import getsource
            from textwrap import dedent
            src=dedent(getsource(orig)).replace('32,8) if state','self.address.out_features,self.payload.out_features) if state').replace('s[:,:8],s[:,8:]','s[:,:8,:8],s[:,8:]').replace('msg=msg*(rd+w)+mb','msg=F.pad(msg*(rd+w),(0,self.payload.out_features-8))+mb').replace('torch.cat((ns,nb),1)','torch.cat((F.pad(ns,(0,self.payload.out_features-8)),nb),1)')
            env=dict(orig.__globals__);exec(src,env);l.__class__=type('Expanded',(type(l),),{'forward':env['forward']})
            for name in ('address','readaddr'):setattr(l,name,expand(getattr(l,name),rank+8,96))
            l.payload=expand(l.payload,payload,96);l.direct=expand(l.direct,96,payload)
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.1);opt.load_state_dict(ck['optimizer'])
    for p,st in opt.state.items():
        for k in ('exp_avg','exp_avg_sq'):
            v=st[k]
            if v.shape!=p.shape:
                pad=torch.zeros_like(p);pad[tuple(slice(0,i) for i in v.shape)]=v;st[k]=pad
    return m,opt
@torch.inference_mode()
def eval_model(m,ds):
    m.eval();x,y,q=ds;xx,yy=data.swap(x,y,q);out=[]
    for X,Y in ((x,y),(xx,yy)):
        pred=[];nll=0
        for j in range(0,len(x),32):
            xt=torch.from_numpy(X[j:j+32]);yt=torch.from_numpy(Y[j:j+32]);h,_=m.features(xt);lab=yt[yt!=-100];z=F.linear(h[yt!=-100],m.parent.core.emb.weight);pred.extend(z.argmax(1).reshape(-1,4).tolist());nll+=float(F.cross_entropy(z,lab,reduction='sum'))
        out.append((np.array(pred),Y[Y!=-100].reshape(-1,4),nll))
    p,t,nll=out[0];p2,t2,_=out[1];aff=t!=t2
    wrong=p!=t;absent=~(p[:,:,None]==t[:,None,:]).any(-1)
    return dict(n=len(x),paired=int(((~aff)|((p==t)&(p2==t2))).all(1).sum()),errors=int(wrong.sum()),absent=int(absent.sum()),strict=int(((p==t)&(p2==t2)).all(1).sum()),nll=nll/(4*len(x)))
RATES=[.0001,.0005,.0015,.003]
ARMS=[(24,8,r,c,w) for r,c,w in itertools.product(RATES,(.25,1.),(0,12))]+[(k,p,.0005,1.,0) for k,p in itertools.product((24,96),(8,16,32,64)) if (k,p)!=(24,8)]
def train(job):
    seed,arm,steps,tag,confirm=job;k,p,lr,clip,warm=arm;torch.set_num_threads(1);m,opt=model(seed,k,p)
    training=np.load(P/'train.npz');dev=np.load(P/('hold.npz' if confirm else 'dev.npz'));panel=tuple(dev[n] for n in ('x','y','q'))
    pre=eval_model(m,panel);gn=[];rng=np.random.default_rng(seed+37001)
    for step in range(steps):
        ix=rng.choice(4096,32,replace=False)
        for g in opt.param_groups:g['lr']=lr*min(1,(step+1)/max(1,warm))
        m.train();opt.zero_grad(set_to_none=True);loss=m.query_loss(torch.from_numpy(training['x'][ix]),torch.from_numpy(training['y'][ix]));loss.backward();gn.append(float(nn.utils.clip_grad_norm_(m.parameters(),clip)));opt.step()
    end=eval_model(m,panel);write(tag+'.json',dict(seed=seed,arm=arm,steps=steps,pre=pre,end=end,clipped=sum(i>clip for i in gn),mean_norm=np.mean(gn)))
    if confirm:torch.save(m.state_dict(),P/(tag+'.pt'))
def main():
    for label,n,seed in [('train',4096,379101),('dev',256,379102),('hold',1024,379103)]:
        x,y,q=data.build(n,seed);np.savez(P/(label+'.npz'),x=x,y=y,q=q)
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(train,[(9517,a,32,f'screen-{i:02}',False) for i,a in enumerate(ARMS)]))
        ds=[json.loads((P/f'screen-{i:02}.json').read_text()) for i in range(len(ARMS))]
        score=lambda i:(ds[i]['end']['paired'],-ds[i]['end']['nll'])
        opt=max(range(16),key=score);capacity=max(range(16,len(ARMS)),key=score)
        # Same update count for selected optimizer, selected expansion, matched capacity control and native LR.
        sel=list(dict.fromkeys([ARMS[opt],ARMS[capacity],(24,8,.0005,1.,0),(24,8,.003,1.,0)]));write('selection.json',sel)
        list(ex.map(train,[(s,a,128,f'confirm-{s}-{i}',True) for i,a in enumerate(sel) for s in S]))
if __name__=='__main__':main()
