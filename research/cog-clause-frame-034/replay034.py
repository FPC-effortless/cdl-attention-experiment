from exp034 import *
from marker032 import altlayer
import reglayer033 as reg
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m=base(seed);l=m.m.parent.core.blocks[0];out={}
    for mark in ('Log','Desk','Local file','Local note','New file','Local File'):
        rows=[]
        for w,n,p in panel():
            for src in (0,1):
                for j,(t,y) in enumerate(make_rows(w,n,p,src,'match','far')):
                    t=change(t,mark);rev=t.index(p[src]+':')+len(p[src]);digit=t.index('.',rev)-1
                    head=[r for r in re.finditer(re.escape(mark)+':',t)]
                    edges=[v for r in head[:2] for v in range(r.start()+1,r.end()) if t[v-1].isalpha() and not t[v].isalpha()]
                    rows.append((t,y,edges,t.index('.'),rev,digit,j<4))
        res={}
        for mode in ('native','block_load','block_sample','block_both','oracle_timing','oracle_gain','oracle_both'):
            flags=[]
            for i in range(0,len(rows),64):
                batch=rows[i:i+64];hooks=[];native=reg.delta
                def override(which):
                    def fn(mod,args,z):
                        z=z.clone()
                        for j,r in enumerate(batch):
                            if mode in ('oracle_timing','oracle_both'):
                                z[j]=-24;z[j,r[3 if which=='load' else 4]]=24
                            else:z[j,r[2]]=-24
                        return z
                    return fn
                if mode in ('block_load','block_both','oracle_timing','oracle_both'):hooks.append(l.load_key.register_forward_hook(override('load')))
                if mode in ('block_sample','block_both','oracle_timing','oracle_both'):hooks.append(l.sample_match.register_forward_hook(override('sample')))
                def gfix(k,v,q,g,b):
                    g=g.clone()
                    for j,r in enumerate(batch):g[j,r[5]]=float(r[6])
                    return native(k,v,q,g,b)
                try:
                    if mode in ('oracle_gain','oracle_both'):reg.delta=gfix
                    pred=m(s.old.ids([r[0] for r in batch]))[:,-1].argmax(1)
                    flags.extend((pred==torch.tensor([r[1] for r in batch])).tolist())
                finally:
                    for h in hooks:h.remove()
                    reg.delta=native
            a=np.array(flags).reshape(-1,2,2,4);res[mode]=np.stack((a[...,0].all(2).sum(1),a.all((1,2,3))),1).tolist()
        out[mark]=res
    dump(f'replay-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
