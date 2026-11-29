"""Supervise the actual final background read using training-only digit targets."""
from prime import *
def run(job):
    seed,mode=job;m=start(seed)
    params=[v for part in [m.parent.local,m.parent.core.blocks[0].address,m.parent.core.blocks[0].readaddr] for v in part.parameters()]
    opt=torch.optim.AdamW(params,lr=.001,betas=(.9,.95));rng=np.random.default_rng(21201)
    for step in range(240):
        ns=names_batch(rng);mat=addresses(m,ns,rng.integers(4,size=16));y=torch.arange(16)
        loss=F.cross_entropy(12*mat,y)+F.cross_entropy(12*mat.T,y)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1);opt.step()
    rng=np.random.default_rng(21202)
    opt=torch.optim.AdamW(m.parameters(),lr=.0006,betas=(.9,.95))
    p=m.parent;l=p.core.blocks[0]
    code=torch.cat([torch.eye(4),-torch.eye(4)],1)*.6
    history=[]
    for step in range(640):
        rows=[]
        for _ in range(2):
            a,b=roster(rng,rng.random()<.8);x,y=rng.choice(4,2,replace=False);rows+=quartet(a,b,x,y)
        x=s.old.ids([t for t,_ in rows]);y=torch.tensor([v for _,v in rows])
        logits,st=m(x,carry=True);z=logits[:,-1]
        loss=F.cross_entropy(z,y)
        z4=z.reshape(-1,4,z.size(-1));y4=y.reshape(-1,4)
        diff=z4[:,:2]-z4[:,2:];gap=diff.gather(2,y4[:,:2,None])-diff.gather(2,y4[:,2:,None])
        loss+=.4*F.softplus(2-gap).mean()
        if mode!='control':
            h,_,_=p.local(x[:,-5:],p.core.emb);q=F.normalize(l.readaddr(l.norm(h[:,-1]))[:,8:],dim=-1)
            bank=st[0][0][1][:,8:];msg=(q[:,None]@bank).squeeze(1)
            # A position-only control uses the same four codes and owner-swap quartets.
            tgt=y-48 if mode=='binding' else torch.tensor([int(t[t.index('.')-1]) for t,_ in rows])
            loss+=4*F.mse_loss(msg,code[tgt])
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
        if step in (159,319,639):
            history.append([sum(all(a) for a in test(m,s.DEV_NAMES)),sum(all(a) for a in test(m,s.NAMES))]);m.train()
    tag=f'value-{seed}-{mode}';torch.save(m.state_dict(),ROOT/(tag+'.pt'))
    d={k:test(m,ns) for k,ns in [('fresh',FRESH),('second_roster',s.TEST_NAMES),('familiar',s.NAMES)]}
    (ROOT/(tag+'.json')).write_text(json.dumps(dict(history=history,match=match_test(m),**d,standard=s.assess(m,seed,True,True))))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(4) as ex:list(ex.map(run,[(seed,mode) for mode in ('binding','control','position') for seed in s.SEEDS]))
