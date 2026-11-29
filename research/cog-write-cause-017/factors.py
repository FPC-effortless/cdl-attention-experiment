"""Factorial replay of the original background delta writes, frozen native COG."""
import json,sys,itertools
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"cog-load-transfer-015"))
import sweep as s

def terms(m,x,hist):
    p=m.parent;l=p.core.blocks[0];h,_,ax=p.local(x,p.core.emb,hist)
    u=l.norm(h);role=ax[0].argmax(-1)==0
    return dict(k=F.normalize(l.address(u)[...,8:],dim=-1),v=l.payload(u).tanh(),
                r=role.float(),g=l.write(u).squeeze(-1).sigmoid().square())
def replay(start,k,v,r,g,erase=True,insert=True):
    B=start
    for i in range(k.size(1)):
        key=k[:,i,:,None];old=(key.transpose(1,2)@B).squeeze(1)
        innovation=v[:,i]*insert-old*erase
        B=B+key*((g[:,i]*r[:,i])[:,None]*innovation)[:,None,:]
    return B
def with_bank(st,B):
    layers=list(st[0]);h,bank=layers[0];layers[0]=h,torch.cat((bank[:,:8],B),1)
    return (layers,*st[1:])
@torch.inference_mode()
def run(seed):
    m=s.setup(seed,False).eval();_,(_,worlds)=s.old.split(seed)
    rows=[(w,f) for w in worlds for f in range(4) if s.old.parity(w,f)==1]
    out={}
    for panel in ('load','source','initial'):
        rng=np.random.default_rng(3315);res=defaultdict(list);maxerr=0
        for ix in range(0,len(rows),20):
            dst=[];don=[];ys=[]
            for w,f in rows[ix:ix+20]:
                if panel=='load':
                    a=s.render(w,f,s.NAMES,s.FAMILIES[f],2,rng)
                    cut=a[0][0].index('What code');beg=cut-24
                    b=[(x[:beg]+' '*24+x[cut:],y) for x,y in a]
                else:
                    a=s.render(w,f,s.NAMES,s.TEST_WORDS,0,rng)
                    beg=a[0][0].index('True:');cut=beg+(4 if panel=='source' else 1)
                    b=s.render(w,f,s.NAMES,s.FAMILIES[f],0,rng) if panel=='source' else [(x[:beg]+s.TEST_WORDS[1-j//2][0]+x[beg+1:],y) for j,(x,y) in enumerate(a)]
                dst.extend(x for x,y in a);don.extend(x for x,y in b);ys.extend(y for x,y in a)
            x=s.old.ids(dst);d=s.old.ids(don);assert torch.equal(x[:,:beg],d[:,:beg]) and torch.equal(x[:,cut:],d[:,cut:])
            _,before=m(x[:,:beg],carry=True);_,after=m(x[:,:cut],carry=True);_,other=m(d[:,:cut],carry=True)
            B=before[0][0][1][:,8:];a=terms(m,x[:,beg:cut],before[1]);b=terms(m,d[:,beg:cut],before[1])
            def score(tag,bank):
                pred=m(x[:,cut:],state=with_bank(after,bank))[:,-1].argmax(-1).reshape(-1,4)
                res[tag].extend(pred.tolist())
                return pred
            for n in range(5):
                for subset in itertools.combinations("kvgr",n):
                    pars={k:(b if k in subset else a)[k] for k in a}
                    bank=replay(B,**pars);tag="".join(subset) or "native"
                    pp=score(tag,bank)
                    if n in (0,4):
                        ref=(after if n==0 else other)[0][0][1][:,8:]
                        maxerr=max(maxerr,(bank-ref).abs().max().item())
                        assert torch.equal(pp,m(x[:,cut:],state=with_bank(after,ref))[:,-1].argmax(-1).reshape(-1,4))
            score("no_writes",B)
            score("erase_only",replay(B,**a,insert=False))
            score("insert_only",replay(B,**a,erase=False))
            if panel=="load":
                t=x[:,beg:cut];digit=(t>=48)&(t<=57);name=torch.zeros_like(digit)
                for j in (5,6,7,17,18,19):name[:,j]=True
                for label,mask in (("digit",digit),("name",name),("other",~(digit|name))):
                    score("skip_"+label,replay(B,**{**a,"g":a["g"]*(~mask)}))
                    score("only_"+label,replay(B,**{**a,"g":a["g"]*mask}))
            res['truth'].extend(torch.tensor(ys).reshape(-1,4).tolist())
        out[panel]=dict(data=dict(res),maxerr=maxerr)
    Path(__file__).with_name(f"seed-{seed}.json").write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,s.SEEDS))
