"""Exchange matched first-layer digit updates while preserving every marker and query byte."""
from exp034 import *
import reglayer033 as reg
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m=base(seed);out={}
    for mark in ('Desk','Local file','Note'):
        texts=[];ys=[]
        for w,n,p in panel():
            for src in (0,1):
                for t,y in make_rows(w,n,p,src,'match','far'):texts.append(t);ys.append(y)
        scores={}
        for mode in ('gain','initial_gain','later_gain','direction','payload','entire_write','first_two','last_two','revision'):
            flags=[]
            for i in range(0,len(texts),64):
                clean=texts[i:i+64];bad=[change(t,mark) for t in clean];ix=torch.arange(len(clean))[:,None]
                def digits(rows):return torch.tensor([[j for j,c in enumerate(t) if c.isdigit()] for t in rows])
                a,b=digits(clean),digits(bad);d={};native=reg.delta
                def capture(k,v,q,g,s):
                    for n,z in zip(('k','v','g'),(k,v,g)):d[n]=z[ix,a]
                    return native(k,v,q,g,s)
                def inject(k,v,q,g,s):
                    z=[k,v,g];cols={'initial_gain':[0,1],'later_gain':[3,4],'first_two':[0,1],'last_two':[3,4],'revision':[2]}.get(mode,range(5))
                    fields={'direction':[0],'payload':[1],'gain':[2],'initial_gain':[2],'later_gain':[2]}.get(mode,[0,1,2])
                    for j in fields:
                        z[j]=z[j].clone();z[j][ix,b[:,cols]]=d[('k','v','g')[j]][:,cols]
                    return native(z[0],z[1],q,z[2],s)
                try:
                    reg.delta=capture;m(s.old.ids(clean));reg.delta=inject
                    pred=m(s.old.ids(bad))[:,-1].argmax(-1);flags.extend((pred==torch.tensor(ys[i:i+64])).tolist())
                finally:reg.delta=native
            a=np.array(flags).reshape(-1,2,2,4);scores[mode]=[int(a[...,0].all(2).sum()),int(a.all((1,2,3)).sum())]
        out[mark]=scores
    dump(f'graft-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
