"""Matched address priming with role preservation and optional digit-payload supervision."""
from hard import *
def run(job):
    seed,mode=job;m=start(seed);p=m.parent;l=p.core.blocks[0]
    with torch.no_grad():
        p.local.typ.weight.mul_(.1);p.local.typ.bias.zero_();p.local.typ.bias[0]=1
    mods=[p.local,l.norm,l.address,l.readaddr,p.core.emb]
    enc=[v for part in mods for v in part.parameters()]
    opt=torch.optim.AdamW(enc+list(l.payload.parameters())+list(l.write.parameters()),lr=.001,betas=(.9,.95))
    rng=np.random.default_rng(2190);history=[]
    for step in range(800):
        ns=batch(rng,step%3);digits=rng.integers(4,size=16)
        x=s.old.ids([f' {n}:{d}' for n,d in zip(ns,digits)]+[f'  {n}?' for n in ns])
        h,_,ax=p.local(x,p.core.emb);u=l.norm(h[:,-1])
        k=F.normalize(l.address(u[:16])[:,8:],dim=-1);q=F.normalize(l.readaddr(u[16:])[:,8:],dim=-1)
        mat=16*q@k.T;y=torch.arange(16)
        loss=F.cross_entropy(mat,y)+F.cross_entropy(mat.T,y)
        if mode!='address':
            ty=ax[0][:,-1];target=torch.full_like(ty,1/6);target[:,0]=.5
            loss-=2*(target*ty.log_softmax(1)).sum(1).mean()
        if mode=='role_value':
            code=torch.cat([torch.eye(4),-torch.eye(4)],1)*.7
            loss+=3*F.mse_loss(l.payload(u[:16]).tanh(),code[torch.tensor(digits)])
            loss+=F.mse_loss(l.write(u[:16]).sigmoid().square(),torch.full((16,1),.8))
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    history.append(match_test(m))
    for v in enc:v.requires_grad_(False)
    opt=torch.optim.AdamW((v for v in m.parameters() if v.requires_grad),lr=.0006,betas=(.9,.95))
    rng=np.random.default_rng(21202)
    for step in range(480):
        rows=[]
        for _ in range(2):
            ns=roster(rng,rng.random()<.8);ds=rng.choice(4,2,replace=False);rows+=quartet(*ns,*ds)
        loss=loss_for(m,rows,'rank');opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    tag=f'preserve-{seed}-{mode}';torch.save(m.state_dict(),ROOT/(tag+'.pt'))
    d={k:test(m,ns) for k,ns in [('dev',s.DEV_NAMES),('fresh',FRESH),('familiar',s.NAMES),('second_roster',s.TEST_NAMES)]}
    (ROOT/(tag+'.json')).write_text(json.dumps(dict(match=history+[match_test(m)],**d,standard=s.assess(m,seed,True,True))))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(5) as ex:list(ex.map(run,[(seed,mode) for mode in ('role_value','role','address') for seed in s.SEEDS]))
