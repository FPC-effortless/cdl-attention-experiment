"""Learn one-letter distinctions, then preserve all parameters in the address path."""
from prime import *
def batch(rng,axis):
    ns=[]
    while len(ns)<16:
        a,_=roster(rng,True)
        letters=rng.choice(26,4,replace=False)
        family=[a[:axis]+chr((65 if axis==0 else 97)+int(c))+a[axis+1:] for c in letters]
        if not set(family).intersection(BLOCK|set(ns)):ns+=family
    return ns
def run(job):
    seed,mode=job;m=start(seed);rng=np.random.default_rng(2190);p=m.parent;l=p.core.blocks[0]
    modules=[p.local,l.norm,l.address,l.readaddr,p.core.emb]
    params=[v for mod in modules for v in mod.parameters()]
    if mode=='calibrated':
        with torch.no_grad():
            p.local.typ.weight.mul_(.1);p.local.typ.bias.zero_();p.local.typ.bias[0]=1.
    opt=torch.optim.AdamW(params,lr=.001,betas=(.9,.95))
    trace=[match_test(m)]
    for step in range(1200):
        ns=batch(rng,step%3);mat=addresses(m,ns,rng.integers(4,size=16));y=torch.arange(16)
        loss=F.cross_entropy(16*mat,y)+F.cross_entropy(16*mat.T,y)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
        if step in (239,599,1199):trace.append(match_test(m))
    for v in params:v.requires_grad_(False)
    opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.0006,betas=(.9,.95))
    rng=np.random.default_rng(21202)
    for step in range(480):
        rows=[]
        for _ in range(2):
            ns=roster(rng,rng.random()<.8);ds=rng.choice(4,2,replace=False);rows+=quartet(*ns,*ds)
        loss=loss_for(m,rows,'rank')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    trace.append(match_test(m));tag=f'hard-{seed}-{mode}';torch.save(m.state_dict(),ROOT/(tag+'.pt'))
    d={k:test(m,ns) for k,ns in [('dev',s.DEV_NAMES),('fresh',FRESH),('familiar',s.NAMES),('second_roster',s.TEST_NAMES)]}
    (ROOT/(tag+'.json')).write_text(json.dumps(dict(match=trace,**d,standard=s.assess(m,seed,True,True))))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(4) as ex:list(ex.map(run,[(seed,m) for m in ('calibrated','native') for seed in s.SEEDS]))
