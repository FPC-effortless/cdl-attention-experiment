import math, torch
from binding import BoundLM, joint_scan, route
from model import GeoLM,evolve

torch.set_num_threads(1)
torch.manual_seed(42)

def leaves(x):
    if isinstance(x,tuple):
        for y in x: yield from leaves(y)
    else: yield x

def counterexample():
    # Reproduce the audit's collision and separate it with the joint moment.
    w=torch.tensor([.5,.25],dtype=torch.float64).reshape(1,2,1,1)
    a=1-w; rot=torch.exp(1j*torch.tensor([.8,.8],dtype=torch.float64)).reshape(1,2,1)
    v1=torch.tensor([[[.5,0.],[0.,.75]]],dtype=torch.float64)
    v2=torch.tensor([[[0.,.5],[.75,0.]]],dtype=torch.float64)
    p0=torch.zeros(1,1,2,dtype=torch.float64); j0=torch.zeros(1,1,1,2,dtype=torch.complex128)
    p1=evolve(a,w*v1[:,:,None],p0)[:,-1]; p2=evolve(a,w*v2[:,:,None],p0)[:,-1]
    torch.testing.assert_close(p1,p2,atol=0,rtol=0)
    j1=joint_scan(a,w,rot,v1,j0)[:,-1]; j2=joint_scan(a,w,rot,v2,j0)[:,-1]
    assert not torch.allclose(j1,j2)
    # Imaginary component isolates earlier contribution in this two-event case.
    for v,j,p in [(v1,j1,p1),(v2,j2,p2)]:
        earlier=j.imag.squeeze(-2)/math.sin(.8)
        latest=(p-earlier)/.25
        torch.testing.assert_close(latest.squeeze(1),v[:,1],atol=1e-12,rtol=1e-12)
    print('Audit collision: identical P, joint difference norm',float((j1-j2).norm()),'; both latest values recovered (known two-write schedule only)')

def model_checks():
    x=torch.randint(0,256,(2,37)); cfg=dict(d=32,ff=64,slots=8,key=8,value=12,phases=3,rotation='learned',chunk=7)
    torch.manual_seed(99); original=GeoLM(**cfg)
    for rank,topk,norm in [(0,0,False),(0,1,False),(0,0,True),(4,0,False),(4,2,True),(12,0,False)]:
        torch.manual_seed(99); m=BoundLM(**cfg,rank=rank,topk=topk,normalize=norm)
        if rank:
            with torch.no_grad():
                for layer in m.layers:layer.mem.joint_out.weight.normal_(0,.1)
        y,s=m(x); st=None; ys=[]
        for t in x.split([1,3,12,21],1):
            o,st=m(t,st);ys.append(o)
        torch.testing.assert_close(y,torch.cat(ys,1),atol=2e-5,rtol=2e-5)
        for a,b in zip(leaves(s),leaves(st)):torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
        z,_=m(torch.cat([x[:,:19],torch.randint(0,256,(2,18))],1))
        torch.testing.assert_close(y[:,:19],z[:,:19],atol=2e-5,rtol=2e-5)
        if (rank,topk,norm)==(0,0,False):torch.testing.assert_close(y,original(x)[0],atol=0,rtol=0)
        y.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        print('PASS rank/topk/normalize',rank,topk,norm)
    a=torch.randn(5,8,requires_grad=True); w=route(a,2); assert torch.all((w!=0).sum(-1)==2)
    w.square().sum().backward(); assert torch.isfinite(a.grad).all()
    print('PASS exact top-2 forward, dense surrogate gradient')

if __name__=='__main__':
    counterexample();model_checks()
    for rank in [0,4,8,32]:
        m=BoundLM(rank=rank)
        with torch.inference_mode(): _,s=m(torch.zeros(1,1,dtype=torch.long))
        print('default rank',rank,'parameters',sum(p.numel() for p in m.parameters()),'state bytes',sum(x.numel()*x.element_size() for x in leaves(s)))
    print('torch',torch.__version__,'CUDA',torch.cuda.is_available(),'optimizer updates: 0')
