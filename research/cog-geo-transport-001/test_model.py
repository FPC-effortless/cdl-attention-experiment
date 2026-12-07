import torch
from model import GeoLM, evolve

torch.set_num_threads(1)
torch.manual_seed(42)

def test_scan():
    for n in [1,2,3,7,16,33,129]:
        for complex_ in [False, True]:
            a = torch.rand(2,n,3,1, dtype=torch.float64)
            if complex_: a = a * torch.exp(1j*torch.rand(2,n,3,1,dtype=torch.float64))
            b = torch.randn(2,n,3,4,dtype=a.dtype); s = torch.randn(2,3,4,dtype=a.dtype)
            out=[]; h=s
            for i in range(n):
                h=a[:,i]*h+b[:,i];out.append(h)
            torch.testing.assert_close(evolve(a,b,s),torch.stack(out,1),atol=1e-12,rtol=1e-12)

def test_model():
    model=GeoLM(d=32,ff=64,slots=8,key=8,value=12,phases=3,rotation='learned',chunk=17).eval()
    t=torch.randint(0,256,(2,71)); y,s=model(t)
    ys=[]; st=None
    for v in t.split([1,13,3,22,32],1):
        o,st=model(v,st);ys.append(o)
    torch.testing.assert_close(y,torch.cat(ys,1),atol=2e-5,rtol=2e-5)
    y2,_=model(torch.cat((t[:,:43],torch.randint(0,256,(2,28))),1))
    torch.testing.assert_close(y[:,:43],y2[:,:43],atol=2e-5,rtol=2e-5)
    def leaves(s):
        if isinstance(s,tuple):
            for v in s:yield from leaves(v)
        else:yield s
    for a,b in zip(leaves(s),leaves(st)):
        torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
    assert sum(v.numel()*v.element_size() for v in leaves(s))==sum(v.numel()*v.element_size() for v in leaves(model(t[:,:1])[1]))
    import io
    buf=io.BytesIO();torch.save(s,buf);buf.seek(0);restored=torch.load(buf,weights_only=True)
    a,_=model(t[:,:5],s);b,_=model(t[:,:5],restored);torch.testing.assert_close(a,b,atol=0,rtol=0)
    loss=torch.nn.functional.cross_entropy(y[:,:-1].reshape(-1,256),t[:,1:].reshape(-1));loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

def test_rotation_and_isolation():
    p=torch.tensor([[[2.,3.],[4.,5.]]]); z=torch.ones(1,2,1,dtype=torch.complex128)
    a=torch.tensor([[[[0.],[1.]]]])
    b=torch.tensor([[[[7.,8.],[0.,0.]]]])
    out=evolve(a,b,p)
    assert torch.equal(out[0,0,0],torch.tensor([7.,8.])) and torch.equal(out[0,0,1],p[0,1])
    r=torch.exp(1j*torch.tensor(.3,dtype=torch.float64)); af=torch.ones(1,100,2,1,dtype=torch.complex128)*r
    out=evolve(af,torch.zeros_like(af),z)
    torch.testing.assert_close(out[:,-1],r**100*z,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(out.abs(),torch.ones_like(out.real),atol=1e-12,rtol=1e-12)

if __name__=='__main__':
    test_scan();print('PASS: 14 real/complex scan cases')
    test_model();print('PASS: causality, chunk/stream, state size, restore, gradients')
    test_rotation_and_isolation();print('PASS: rotation norm/phase, ideal hard-write isolation')
    m=GeoLM(); print('Default parameters:',sum(p.numel() for p in m.parameters()))
    _,s=m(torch.zeros(1,1,dtype=torch.long)); print('Default per-session state bytes:',sum(a.numel()*a.element_size() for tail,mem in s for a in (tail,*mem)))
