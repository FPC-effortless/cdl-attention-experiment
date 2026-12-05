"""Fixed-proposal COG relation scoring on natural Re²-DocRED articles."""
import argparse, collections, json, math, random, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cog-real-relations'))
from train import CUTS,Model,doc,encode,groups,metrics,owners,predicted,read

class Readout(nn.Module):
    def __init__(self,R,w=40):
        super().__init__()
        self.mix=nn.Sequential(nn.Linear(4*w,2*w),nn.GELU(),nn.Linear(2*w,R))
        nn.init.zeros_(self.mix[-1].weight);nn.init.zeros_(self.mix[-1].bias)
    def forward(self,h,t,c1,c2,base):
        return base+self.mix(torch.cat([h,t,c1,c2],-1))

def sentence_plan(gs,ends):
    n=len(gs);S=len(ends)
    sid=np.searchsorted(ends,np.arange(ends[-1]),side='right')
    near=np.full((n,S),S,np.int64)
    for i,g in enumerate(gs):
        ss=sid[np.array([a for a,b in g[:4]])]
        near[i]=np.abs(ss[:,None]-np.arange(S)).min(0)
    cost=near[:,None]+near[None,:]
    # First break distance ties toward sentences near both endpoints;
    # use their original order as the final deterministic tie break.
    cost=cost*(S+1)+np.maximum(near[:,None],near[None,:])
    order=np.argsort(cost,axis=-1,kind='stable')
    if S==1:order=np.repeat(order,2,axis=-1)
    return torch.from_numpy(order[:,:,:2].copy()),torch.from_numpy(order[:,:,-2:].copy())

def make_features(frozen,z,gs,ends,plan=True):
    # Same aggregation as RELATION-001, now exposed for the small scorer.
    n=len(gs)
    if not n:
        return z.new_zeros((0,z.shape[-1])),z.new_zeros((len(ends),z.shape[-1])),None,None
    g=[spans[:4] for spans in gs]
    ab=torch.as_tensor([p for spans in g for p in spans])
    dst=torch.as_tensor([i for i,spans in enumerate(g) for _ in spans])
    h=frozen.span(torch.cat([z[ab[:,0]],z[ab[:,1]-1]],-1))
    h=h.new_zeros((n,h.shape[-1])).index_add(0,dst,h)
    h=h/torch.tensor([len(v) for v in g])[:,None]
    if not plan:return h.detach(),None,None,None
    start=[0,*ends[:-1]]
    context=torch.stack([z[a:b].mean(0) if b>a else z.new_zeros(z.shape[-1]) for a,b in zip(start,ends)])
    near,far=sentence_plan(gs,ends)
    return h.detach(),context.detach(),near,far

@torch.no_grad()
def decode(frozen,raw,rel):
    out=[]
    for start in range(0,len(raw),16):
        source=raw[start:start+16]
        docs=[doc(d,rel) for d in source]
        x,_=encode(docs);Z,T=frozen(x); tag=T.argmax(-1).numpy()
        for i,(d,r) in enumerate(zip(docs,source)):
            gs=groups(predicted(tag[i],len(d['toks'])),d['toks'])
            end=np.cumsum([len(s) for s in r['sents']]).tolist()
            h,c,near,far=make_features(frozen,Z[i],gs,end)
            mapped=owners(gs,d)
            ids=[a if a is not None else -1-j for j,a in enumerate(mapped)]
            idx=collections.defaultdict(list)
            for j,v in enumerate(mapped):
                if v is not None:idx[v].append(j)
            positive=collections.defaultdict(list)
            for a,b,r in d['exact']:
                for l in idx[a]:
                    for k in idx[b]:
                        if l!=k:positive[(l,k)].append(r)
            out.append((d,h,c,near,far,ids,dict(positive)))
    return out

def logits(frozen,head,f,idx,arm):
    _,h,c,near,far,ids,_=f
    a,b=idx.unbind(-1); ha=h[a];hb=h[b]
    l=frozen.left(ha);r=frozen.right(hb)
    base=frozen.out(l*r)+frozen.h(ha)+frozen.t(hb)
    if arm=='base':return base
    if arm=='endpoints':u,v=ha,hb
    else:
        loc=(near if arm=='near' else far)[a,b]
        u,v=c[loc].unbind(1)
    return head(ha,hb,u,v,base)

def fit(frozen,head,features,opt,arm,seed):
    random.seed(seed)
    ord=list(range(len(features)));random.shuffle(ord)
    head.train()
    for st in range(0,len(ord),12):
        pred=[];target=[]
        for j in ord[st:st+12]:
            row=features[j];n=len(row[5]);pos=row[6]
            if n<2:continue
            remaining=[(a,b) for a in range(n) for b in range(n) if a!=b and (a,b) not in pos]
            # Match pair batches across readouts for each seed/epoch.
            pairs=list(sorted(pos))+random.sample(remaining,min(256,len(remaining)))
            if not pairs:continue
            y=logits(frozen,head,row,torch.tensor(pairs),arm)
            t=torch.zeros_like(y)
            rr=[(i,r) for i,ab in enumerate(pairs) for r in pos.get(ab,())]
            if rr:
                a,b=zip(*rr);t[a,b]=1
            pred.append(y);target.append(t)
        if not pred: continue
        loss=F.binary_cross_entropy_with_logits(torch.cat(pred),torch.cat(target),pos_weight=torch.tensor(12.))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()

@torch.no_grad()
def eval_rows(frozen,head,panel,arm,cut=.05):
    rows=[]
    for d,h,c,near,far,ids,pos in panel:
        n=len(ids);p={}
        if n>1:
            ix=torch.cartesian_prod(torch.arange(n),torch.arange(n))
            ix=ix[ix[:,0]!=ix[:,1]]
            s=logits(frozen,head,(d,h,c,near,far,ids,pos),ix,arm).sigmoid().numpy()
            for L,R in zip(*np.where(s>=cut)):
                a,b=ix[L].tolist();key=ids[a],ids[b],int(R)
                p[key]=max(p.get(key,0),float(s[L,R]))
        existing=set(ids)
        cap={k for k in d['exact'] if k[0] in existing and k[1] in existing}
        rows.append((d,p,ids,cap,None))
    return rows

def compact(rows):
    return [dict(title=d['title'],predictions=[[a,b,r,float(s)] for (a,b,r),s in sorted(p.items())],
                 gold=[list(x) for x in sorted(d['exact'])],cross=[list(x) for x in sorted(d['cross'])]) for d,p,_,_,_ in rows]

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--epochs',type=int,default=4)
    a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(a.seed)
    raw,_=read()
    codes=sorted({r['r'] for d in raw[0] for r in d['labels']})
    all_codes=codes+sorted({r['r'] for part in raw for d in part for r in d['labels']}-set(codes))
    rel={c:i for i,c in enumerate(all_codes)}
    Path('RELATION_CODES.json').write_text(json.dumps({v:c for c,v in rel.items()},indent=2)+'\n')
    frozen=Model('local',len(codes)).eval()
    origin=Path('../cog-real-relations')/f'local-{a.seed}.pt'
    frozen.load_state_dict(torch.load(origin,map_location='cpu',weights_only=True))
    frozen.requires_grad_(False)
    train,dev,test=[decode(frozen,part,rel) for part in raw]
    print('fixed features',*map(len,(train,dev,test)),flush=True)
    init=Readout(len(codes)).state_dict()
    allm={}
    for arm in ('base','near','far','endpoints'):
        head=Readout(len(codes));head.load_state_dict(init);opt=torch.optim.AdamW(head.parameters(),lr=.0015)
        best=-1;hist=[]
        for epoch in range(1 if arm=='base' else a.epochs):
            st=time.monotonic()
            if arm!='base':fit(frozen,head,train,opt,arm,a.seed+epoch)
            ev=eval_rows(frozen,head,dev,arm)
            m=max((metrics(ev,c) for c in sorted(set(CUTS+(.05,.075,.975)))),key=lambda x:x['F1'])
            hist.append(m)
            if m['F1']>best:
                best=m['F1'];cut=m['threshold'];best_epoch=epoch+1
                ck={k:v.clone().detach() for k,v in head.state_dict().items()}
            print(json.dumps(dict(arm=arm,epoch=epoch+1,seconds=time.monotonic()-st,dev=m)),flush=True)
        head.load_state_dict(ck)
        if arm!='base':torch.save(ck,f'{arm}-{a.seed}.pt')
        rows=eval_rows(frozen,head,test,arm,cut=cut)
        val=metrics(rows,cut)
        def at_precision(dv,target):
            feasible=[metrics(dv,c) for c in np.arange(.975,.99995,.0005)]
            ok=[m for m in feasible if m['precision']>=target and m['predictions']>=30]
            return max(ok,key=lambda m:m['recall']) if ok else None
        strict_dev=eval_rows(frozen,head,dev,arm,.975)
        strict=at_precision(strict_dev,.8)
        strict_test=metrics(eval_rows(frozen,head,test,arm,strict['threshold']),strict['threshold']) if strict else None
        allm[arm]={'history':hist,'test':val,'best_epoch':best_epoch,'learned_params':0 if arm=='base' else sum(v.numel() for v in head.parameters()),'dev_high_precision':strict,'test_high_precision':strict_test}
        Path(f'{arm}-{a.seed}.predictions.json').write_text(json.dumps(compact(rows),separators=(',',':'))+'\n')
        print(json.dumps(dict(arm=arm,test=val,high_precision_test=strict_test)),flush=True)
    Path(f'fit-{a.seed}.json').write_text(json.dumps(allm,indent=2)+'\n')

if __name__=='__main__':main()
