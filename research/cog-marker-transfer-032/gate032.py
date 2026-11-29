"""Locate lexical interference by independently suppressing marker-boundary register loads or samples."""
from marker032 import *
@torch.inference_mode()
def run(seed):
    torch.set_num_threads(1);m=model(seed);l=m.parent.core.blocks[0];rows=panel();out={}
    local=m.parent.local;cache={}
    def observe(mod,args):cache['x']=args[0]
    spy=local.register_forward_pre_hook(observe)
    for mark,mode in itertools.product(('Note','Log','Memo'),('normal','block_load','block_sample','block_both','rule_load_only')):
        hooks=[]
        def replace(mod,args,z):
            x=cache['x'];v=z.clone()
            for n,seq in enumerate(x.tolist()):
                t=bytes(seq).decode('ascii')
                if mode=='rule_load_only':
                    idx=t.index('.');v[n]=-24;v[n,idx]=z[n,idx]
                else:
                    idx=[m.end()-1 for m in re.finditer(re.escape(mark)+':',t)][:2]
                    v[n,idx]=-24
            return v
        if mode in ('block_load','block_both','rule_load_only'):hooks.append(l.load_key.register_forward_hook(replace))
        if mode in ('block_sample','block_both'):hooks.append(l.sample_match.register_forward_hook(replace))
        try:out[mark+'_'+mode]=evaluate(m,rows,mark)
        finally:
            for h in hooks:h.remove()
    spy.remove();dump(f'gate-{seed}.json',out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,SEEDS))
