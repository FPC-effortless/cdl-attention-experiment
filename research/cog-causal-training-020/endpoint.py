"""Exact factorization of the gradient through the tied output head and final LayerNorm."""
from causal_fit import *
def run(seed):
    m=s.setup(seed,False).eval();p=m.parent;norm=p.core.norm
    _,(_,ws)=s.old.split(seed)
    cases=[(w,f) for w in ws for f in range(4) if s.old.parity(w,f)==1]
    taps={};hook=norm.register_forward_hook(lambda mod,args,out:taps.update(h=args[0]))
    results=[]
    with torch.no_grad():
        for j in range(0,len(cases),10):
            rows=sum([examples(w,f,s.NAMES,s.FAMILIES[f],2,7000+j+k) for k,(w,f) in enumerate(cases[j:j+10])],[])
            x=s.old.ids([t for t,_ in rows]);y=torch.tensor([v for _,v in rows]);other=torch.arange(len(y)).reshape(-1,2,4).flip(1).flatten()
            m(x);h=taps['h'][:,-1];v=p.core.emb.weight[y[other]]-p.core.emb.weight[y]
            d=v*norm.weight
            z=h-h.mean(1,keepdim=True);sigma=(z.square().mean(1,keepdim=True)+norm.eps).sqrt()
            u=z/sigma;proj=d-d.mean(1,keepdim=True)-u*(d*u).mean(1,keepdim=True)
            fields=torch.stack([v.norm(dim=1),d.norm(dim=1),sigma[:,0],proj.norm(dim=1), (proj/sigma).norm(dim=1)],1)
            results+=fields[(y!=y[other])&(torch.arange(len(y))%8<4)].tolist()
    hook.remove()
    (ROOT/f'head-{seed}.json').write_text(json.dumps(np.mean(results,0).tolist()))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,s.SEEDS))
