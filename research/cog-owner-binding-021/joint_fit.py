"""Test owner-swap practice while retaining the original four-person revision task."""
from owners import *
from causal_fit import examples,forward,SOURCE
def run(job):
    seed,mode=job
    m=s.setup(seed,False)
    m.load_state_dict(torch.load(ROOT.parent/'cog-causal-training-020'/f'{seed}-full-0.pt',weights_only=True))
    rng=np.random.default_rng(21039);names_rng=np.random.default_rng(21603);pool,_=s.old.split(seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.00025,betas=(.9,.95))
    for step in range(240):
        w=pool[rng.integers(len(pool))];f=2*int(rng.integers(2))+w[5]%2
        ns=tuple(rng.choice(s.TRAIN_NAMES,4,replace=False)) if rng.random()<.5 else s.NAMES
        words=SOURCE[rng.integers(len(SOURCE))] if rng.random()<.5 else s.FAMILIES[f]
        n=2 if rng.random()<.75 else 0
        records=examples(w,f,ns,words,n,int(rng.integers(2**31)))
        if mode=='mixed' and step%3==0:
            rows=[]
            for _ in range(2):
                a,b=roster(names_rng,names_rng.random()<.8);x,y=names_rng.choice(4,2,replace=False);rows+=quartet(a,b,x,y)
            loss=loss_for(m,rows,'rank')
        else:loss=forward(m,records,'transplant')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    tag=f'mix-{seed}-{mode}';torch.save(m.state_dict(),ROOT/(tag+'.pt'))
    rec={k:test(m,ns) for k,ns in [('familiar',s.NAMES),('dev',s.DEV_NAMES),('fresh',FRESH),('second_roster',s.TEST_NAMES)]}
    (ROOT/(tag+'.json')).write_text(json.dumps(dict(**rec,standard=s.assess(m,seed,True,True))))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(4) as ex:list(ex.map(run,[(seed,mode) for mode in ('mixed','control') for seed in s.SEEDS]))
