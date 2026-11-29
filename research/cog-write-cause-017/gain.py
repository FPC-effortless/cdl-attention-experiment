"""Does opening the stalled seed's digit gates suffice for native factual revision?"""
from factors import *
@torch.inference_mode()
def run(seed):
    m=s.setup(seed,False);l=m.parent.core.blocks[0];m.eval()
    _,(_,ws)=s.old.split(seed);rows=[(w,f) for w in ws for f in range(4) if s.old.parity(w,f)==1]
    out={}
    for load in (0,2):
        rng=np.random.default_rng(3315);counts=defaultdict(int)
        for i in range(0,len(rows),16):
            cells=sum([s.render(w,f,s.NAMES,s.FAMILIES[f],load,rng) for w,f in rows[i:i+16]],[])
            x,y=s.old.tensor(cells);digits=(x>=48)&(x<=57)
            for target in (None,.001,.25,.85):
                def hook(layer,inputs,output):
                    v=torch.tensor(target**.5).logit()
                    return torch.where(digits[:,:,None],v,output)
                handle=l.write.register_forward_hook(hook) if target is not None else None
                try:counts[str(target)]+=int((m(x)[:,-1].argmax(-1)==y).reshape(-1,4).all(1).sum())
                finally:
                    if handle:handle.remove()
        out[load]=dict(counts)
    return out
if __name__=="__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:r=dict(zip(s.SEEDS,ex.map(run,s.SEEDS)))
    Path(__file__).with_name('gain.json').write_text(json.dumps(r,indent=2))
