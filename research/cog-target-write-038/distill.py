"""Test a training-only target-isolated read-direction loss under ordinary full-context inference."""
from diagnose import *
from compare import predict
import itertools
SEED=388211

def readout(m,x,q,ownerwise):
    """Capture two native matrix messages with ordinary model autograd preserved."""
    layers=m.parent.core.blocks
    pq=torch.from_numpy(q)
    ind=torch.arange(len(x))[:,None]
    envs=[type(l).forward.__globals__ for l in layers]
    assert envs[0] is not envs[1]
    orig=[env['delta'] for env in envs]
    msg=[]
    def wrap(func):
        def record(k,v,q,g,b):
            out,end=func(k,v,q,g,b)
            msg.append(out[ind,pq]);return out,end
        return record
    try:
        for env,func in zip(envs,orig):env['delta']=wrap(func)
        h,_=m.features(torch.from_numpy(x))
    finally:
        for env,func in zip(envs,orig):env['delta']=func
    read=torch.stack(msg,dim=1)
    return h,read

def run(job):
    seed,arm=job
    torch.set_num_threads(1)
    m,opt=model(seed,24,32);teacher,_=model(seed,24,32)
    teacher.eval().requires_grad_(False)
    for g in opt.param_groups:g['lr']=.0005
    x,y,q=data.build(4096,388212)
    rng=np.random.default_rng(seed+SEED)
    loss_sum=np.zeros(2)
    for step in range(128):
        idx=rng.choice(len(x),32,replace=False);xb=x[idx];qb=q[idx]
        iso=np.repeat(xb,4,axis=0);owners=np.tile(np.arange(4),len(xb))
        iso[:,:8]=np.where(np.arange(8)[None,:]//2==owners[:,None],iso[:,:8],0)
        with torch.no_grad():
            _,t=readout(teacher,iso,qb.reshape(-1,1),True)
            t=t[:,:,0,:].reshape(len(xb),4,2,-1).transpose(1,2)
            if arm=='shuffle':t=t.roll(1,0)
        m.train()
        h,r=readout(m,xb,qb,False);yy=torch.from_numpy(y[idx]);mask=yy!=-100
        ce=F.cross_entropy(F.linear(h[mask],m.parent.core.emb.weight),yy[mask])
        direction=(1-F.cosine_similarity(t,r,dim=-1)).mean()
        weight={'control':0.,'weak':.1,'strong':1.,'shuffle':.1}[arm]
        loss=ce+weight*direction;opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        loss_sum+=np.array([ce.item(),direction.item()])
    arrays,scores=predict(m,data.build(3000,388213))
    np.savez_compressed(P/f'distill-{seed}-{arm}.npz',**arrays)
    save(f'distill-{seed}-{arm}.json',dict(scores=scores,mean_loss=(loss_sum/128).tolist()))
    if arm in ('weak','control'):torch.save(m.state_dict(),P/f'distill-{seed}-{arm}.pt')
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        for arm in ('control','weak','strong','shuffle'):list(ex.map(run,[(s,arm) for s in S]))
