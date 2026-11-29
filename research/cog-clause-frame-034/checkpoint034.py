"""Load each evaluated COG-034 variant from its COG-033 base plus fitted policy."""
from exp034 import *
from positive034 import positive
from residual034 import load_res
def load_candidate(seed,variant='veto',held_marker=None):
    if seed not in SEEDS:raise ValueError('Unsupported seed')
    if variant=='positive':return positive(seed)
    if variant=='residual':return load_res(seed)
    if variant!='veto':raise ValueError('Expected veto, positive, or residual')
    fold=held_marker or 'ALL';return loaded(seed,fold,read(ROOT/'choice.json')[fold])
@torch.inference_mode()
def verify():
    torch.set_num_threads(1);out={}
    w,n,p=read(ROOT/'panel2.json')[0]
    for seed in SEEDS:
        for tag in ('veto','positive','residual'):
            m=load_candidate(seed,tag);errs=[]
            for marker in ('Desk','Local file','Log'):
                t=change(make_rows(w,n,p,0,'match','far')[0][0],marker);x=s.old.ids([t]);z=m(x)
                for c in (3,9,16,35,64):
                    _,st=m(x[:,:c],carry=True);errs.append((z[:,c:]-m(x[:,c:],state=st)).abs().max().item())
            assert max(errs)<.002
            out[f'{seed}-{tag}']=max(errs)
    dump('verify.json',out)
if __name__=='__main__':verify()
