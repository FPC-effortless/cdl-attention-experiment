"""Keep native comparator veto eligibility when independently closing register loads."""
from scope035 import *
from oracle035 import assertion_spans
from postlayer import RegisterAwareLayer
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m=base(seed);layer=m.m.parent.core.blocks[0];layer.__class__=RegisterAwareLayer
    class Apply:
        def __call__(self,x):
            rows=[bytes(r) for r in x.tolist()]
            layer.scope_mask=torch.as_tensor(np.array([events(r)[1 if lock=='cue' else 0] for r in rows])) if lock!='none' else None
            self.om=torch.as_tensor(np.asarray([assertion_spans(r.decode('ascii'),mk) for r in rows])) if block else None
            return m(x)
        def veto(self,mod,args,z):return z if self.om is None else z.masked_fill(self.om[...,None],-30)
    obj=Apply();layer.sample_match.register_forward_hook(obj.veto)
    out={}
    for mk,style in [(k,'ordinary') for k in ('Log','Desk','Local file','Daily memo')]+[('Local file',x) for x in ('second','moved','trust')]+[('Log','FreshC')]:
        ds=third() if style=='FreshC' else read(HERE/'confirm.json')[:48 if style=='ordinary' else 16];batch=list(jobs(ds,mk,style));v={}
        for lock,block in [('none',False),('first',False),('cue',False),('cue',True)]:
            v[lock+('/oracle' if block else '')]=measure(obj,batch,len(ds))
        out[mk+'|'+style]=v;store(f'post-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
