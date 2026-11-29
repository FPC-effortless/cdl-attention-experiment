"""Check acquisition, retention and composition in the stalled seed."""
from restart import *
def pair(ns,xs):
    a,b=ns[:2];u,v=xs
    return [(f'Log:           {a}:{x}. Log:           {b}:{y}. What code for {q}?',48+d)
            for x,y in ((u,v),(v,u)) for q,d in ((a,x),(b,y))]
@torch.inference_mode()
def simple_test(m):
    m.eval();names=s.DEV_NAMES
    z,y=s.old.forward(m,single(names));one=int((z.argmax(1)==y).sum())
    from itertools import combinations
    p=[pair((a,b),xy) for a,b in combinations(names,2) for xy in combinations(range(4),2)]
    count=0
    for i in range(0,len(p),8):
        z,y=s.old.forward(m,sum(p[i:i+8],[]));count+=int((z.argmax(1)==y).reshape(-1,4).all(1).sum())
    m.train();return [one,count]
def run(job):
    bridge,rehearse=job;seed=9731;m=s.setup(seed,False)
    rng=np.random.default_rng(20731);middle=np.random.default_rng(8720)
    train,_=s.old.split(seed);opt=torch.optim.AdamW(m.parameters(),lr=.0008,betas=(.9,.95));out={}
    for step in range(448):
        w=train[rng.integers(len(train))];f=2*int(rng.integers(2))+w[5]%2
        ns=tuple(rng.choice(s.TRAIN_NAMES,4,replace=False)) if rng.random()<.5 else s.NAMES
        n=2 if rng.random()<.75 else 0
        rows=examples(w,f,ns,s.FAMILIES[f],n,int(rng.integers(2**31)))
        digits=middle.choice(4,2,replace=False)
        if step<128 or (rehearse and step%4==0): easy=single(ns[:2])
        elif bridge and step<256:easy=pair(ns,digits)+pair(ns[2:],digits)
        elif rehearse and bridge and step%4==1:easy=pair(ns,digits)+pair(ns[2:],digits)
        else:easy=None
        if easy is not None:
            z,y=s.old.forward(m,easy);loss=F.cross_entropy(z,y)
        else:loss=forward(m,rows,'transplant')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        if step in (127,255,447):out[step+1]=simple_test(m)
    flags=s.assess(m,seed,True,True)
    (ROOT/f'bridge-{bridge}-{rehearse}.json').write_text(json.dumps(dict(probes=out,audit=flags)))
    torch.save(m.state_dict(),ROOT/f'bridge-{bridge}-{rehearse}.pt')
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(4) as ex:list(ex.map(run,[(b,r) for b in (0,1) for r in (0,1)]))
