"""Test whether a shared partial training update preserves familiar retrieval."""
from repair import *
import transfer
ALPHAS=[0,.125,.25,.5,.75,1]
def model(seed,a):
    m=s.setup(seed,False)
    goal=torch.load(ROOT/f"{seed}-0.pt",weights_only=True)
    start=m.state_dict()
    for k in start:
        if start[k].is_floating_point():start[k].lerp_(goal[k],a)
    m.load_state_dict(start)
    return m.eval()
@torch.inference_mode()
def score(job):
    seed,j=job
    m=model(seed,ALPHAS[j])
    _,(ws,_)=s.old.split(seed)
    cases=[(w,f) for w in ws for f in range(4) if s.old.parity(w,f)==1]
    rng=np.random.default_rng(seed+18001)
    sample=[cases[k] for k in rng.choice(len(cases),96,replace=False)]
    totals=np.zeros(3,int)
    for k in range(0,len(sample),8):
        c=[];d=[]
        for w,f in sample[k:k+8]:
            clean=s.render(w,f,s.NAMES,s.FAMILIES[f],0,rng)
            load=s.render(w,f,s.NAMES,s.FAMILIES[f],2,rng)
            c+=clean
            d+=load+bystander_rows(load)
        a,y=s.old.forward(m,c)
        b,z=s.old.forward(m,d)
        flags=(b.argmax(1)==z).reshape(-1,8)
        totals+=[(a.argmax(1)==y).reshape(-1,4).all(1).sum().item(),
                 flags[:,:4].all(1).sum().item(),flags.all(1).sum().item()]
    return totals.tolist()
def finish(seed):
    torch.save(model(seed,ALPHAS[WIN]).state_dict(),ROOT/f"{seed}-14.pt")
    audit((seed,14));transfer.run((seed,14))
if __name__=="__main__":
    import repair
    torch.set_num_threads(1)
    repair.CORP=s.old.load_corpus("trace_corpus")
    with ProcessPoolExecutor(3) as pool:
        scores=np.array(list(pool.map(score,[(seed,j) for j in range(6) for seed in s.SEEDS]))).reshape(6,3,3)
    totals=scores.sum(1)
    eligible=[j for j in range(6) if totals[j,0]>=.95*totals[0,0]]
    WIN=max(eligible,key=lambda j:(totals[j,1]+totals[j,2],totals[j,0],-j))
    (ROOT/"blend-selection.json").write_text(json.dumps(dict(alphas=ALPHAS,scores=scores.tolist(),winner=WIN)))
    with ProcessPoolExecutor(3) as pool:list(pool.map(finish,s.SEEDS))
