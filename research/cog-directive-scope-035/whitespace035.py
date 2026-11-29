"""Paired case/first-word audit at the actual whitespace delimiter."""
from scope035 import *
from torch.nn import functional as F
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m=base(seed);out={}
    for stem in ('Local','Daily','Desk','New','Public','Town','Rule','Trust','Blue','Fresh','Memo','Log'):
        for surface in (stem,stem.lower()):
            header=surface+' file';obs=[]
            rows=[change(make_rows(w,n,p,src,'match','far')[j][0],header) for w,n,p in read(HERE/'confirm.json')[:24] for src in (0,1) for j in (0,4)]
            for off in range(0,len(rows),48):
                xs=rows[off:off+48];at=xs[0].index(header)+len(surface)
                assert all(t[at]==' ' and t[at-len(surface):at]==surface for t in xs)
                x=s.old.ids(xs);_,a=m(x[:,:at],carry=True);_,b=m(x[:,at:at+1],state=a,carry=True)
                old=a[0][0][0][2];new=b[0][0][0][2]
                obs.extend(((old-new).abs().amax(1)>1e-4).tolist())
            out[surface]=sum(obs)
    store(f'whitespace-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
