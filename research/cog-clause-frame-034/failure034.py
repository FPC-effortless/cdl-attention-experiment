"""Trace effective gain and endpoint decisions of incumbent and clause veto on matched rows."""
from exp034 import *
import framelayer,reglayer033
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);out={}
    for label,m in [('veto',loaded(seed,'ALL',read(ROOT/'choice.json')['ALL'])),('parent',base(seed))]:
        mod=framelayer if label=='veto' else reglayer033;l=m.layer if label=='veto' else m.m.parent.core.blocks[0]
        scores={}
        for mark in ('Log','Desk','Local file','Note','Memo'):
            gs=[];samples=[];loads=[]
            rows=[]
            for w,n,p in read(ROOT/'worlds.json'):
                for src in (0,1):
                    for j in (0,4):
                        t=change(make_rows(w,n,p,src,'match','far')[j][0],mark);rows.append((t,p[src]))
            for off in range(0,len(rows),32):
                batch=rows[off:off+32];ind=[];dig=[]
                for t,p in batch:
                    start=t.index(p+':');first=t.index(mark+':');ind.append([first+len(mark.split()[0]),first+len(mark),start+len(p)]);dig.append([i for i,c in enumerate(t) if c.isdigit()])
                ix=torch.arange(len(batch))[:,None];native=mod.delta;scan0=mod.scan
                scalars=[]
                def trace(k,v,q,g,b):
                    gs.extend(g[ix,torch.tensor(dig)].tolist());return native(k,v,q,g,b)
                def scan(z,r,state=None):
                    if z.shape[-1]==1:scalars.append((1-r)[...,0])
                    if z.size(-1)==16 and r.shape==z.shape:loads.append((1-r[ix,torch.tensor(ind),0]).tolist())
                    return scan0(z,r,state)
                try:
                    mod.scan=scan;mod.delta=trace;m(s.old.ids([t for t,p in batch]))
                    samples.extend(scalars[0][ix,torch.tensor(ind)].tolist())
                finally:mod.scan=scan0;mod.delta=native
            scores[mark]=dict(gain=np.array(gs).reshape(-1,2,5).mean(0).tolist(),sample=np.array(samples).reshape(-1,2,3).mean(0).tolist(),load=np.array(loads).reshape(-1,2,3).mean(0).tolist())
        out[label]=scores
    dump(f'failure-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
