"""Test residual rescaling and a digit-balanced warmup in the stalled seed."""
from causal_fit import *
from curriculum import simpler
def single(ns):
    return [(f'Log:           {name}:{d}. What code for {name}?',48+d) for name in ns for d in range(4)]
def run(job):
    scale,warm=job;seed=9731;m=s.setup(seed,False)
    with torch.no_grad():
        for l in m.parent.core.blocks:
            l.ff[-1].weight.mul_(scale);l.ff[-1].bias.mul_(scale)
    rng=np.random.default_rng(20731);pool,_=s.old.split(seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.0008,betas=(.9,.95))
    tag=f'{scale}-{warm}';single_scores=[]
    for step in range(320):
        w=pool[rng.integers(len(pool))];f=2*int(rng.integers(2))+w[5]%2
        ns=tuple(rng.choice(s.TRAIN_NAMES,4,replace=False)) if rng.random()<.5 else s.NAMES
        n=2 if rng.random()<.75 else 0
        rows=examples(w,f,ns,s.FAMILIES[f],n,int(rng.integers(2**31)))
        if warm and step<128:
            z,y=s.old.forward(m,single(ns[:2]));loss=F.cross_entropy(z,y)
        else:loss=forward(m,rows,'transplant')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        if step in (31,127,319):
            with torch.inference_mode():
                m.eval();z,y=s.old.forward(m,single(s.DEV_NAMES));single_scores.append(int((z.argmax(1)==y).sum()));m.train()
    data=s.assess(m,seed,True,True)
    (ROOT/f'restart-{tag}.json').write_text(json.dumps(dict(single=single_scores,audit=data)))
    torch.save(m.state_dict(),ROOT/f'restart-{tag}.pt')
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(4) as ex:list(ex.map(run,[(v,w) for v in (1.,.25,.05) for w in (0,1)]))
