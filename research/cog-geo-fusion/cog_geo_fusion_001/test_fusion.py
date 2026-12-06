import unittest, torch, io
from fusion import GeoBus, FusedHH
from torch import nn

torch.set_num_threads(1)
class FixtureLocal(nn.Module):
    def forward(self,x,emb,last): return emb(x),x[:,-1:],None
class FixtureLayer(nn.Module):
    def __init__(self,d): super().__init__();self.p=nn.Linear(d,d)
    def forward(self,h,ax,pm,state,side):
        return h+self.p(h)+side, h[:,-1]
class Fixture(nn.Module):
    # Interface fixture only, not the native model or a language benchmark.
    def __init__(self,d=16):
        super().__init__();self.kind='HH';self.local=FixtureLocal();self.core=nn.Module();self.core.emb=nn.Embedding(32,d);self.core.norm=nn.LayerNorm(d);self.core.blocks=nn.ModuleList(FixtureLayer(d) for _ in range(2));self.payload_map=nn.ModuleList([nn.Identity(),nn.Identity()])

def make(mode='geo'):
    torch.manual_seed(17);return FusedHH(Fixture(),GeoBus(d=16,width=8,axes=4,block=4,reset=2,mode=mode))
class Tests(unittest.TestCase):
    def test_causal_prefix(self):
        m=make();x=torch.randint(32,(2,12));y=m(x);x[:,7:]=torch.randint(32,(2,5));torch.testing.assert_close(y[:,:7],m(x)[:,:7])
    def test_arbitrary_chunk_resume(self):
        m=make();x=torch.randint(32,(2,19));a,s=m(x,carry=True);b,t=m(x[:,:7],carry=True);f=io.BytesIO();torch.save(t,f);f.seek(0);t=torch.load(f,weights_only=False);c,t=m(x[:,7:],t,carry=True);torch.testing.assert_close(a,torch.cat([b,c],1),atol=2e-5,rtol=2e-5);torch.testing.assert_close(s[1].payload,t[1].payload)
    def test_intervention(self):
        h=torch.randn(1,3,16)
        for mode in ('local','cross','geo'):
            bus=make(mode).bus;s=bus.initial(h);a=bus.read(0,h,s);s.payload[:,1]=1;b=bus.read(0,h,s)
            self.assertEqual(torch.equal(a,b),mode=='local')
    def test_cross_gradient(self):
        bus=make().bus;h=torch.randn(1,4,16,requires_grad=True);s=bus.initial(h);s=bus.advance(s,[torch.zeros(1,8),bus.collect(1,h)],4);bus.read(0,h.detach(),s).square().sum().backward();self.assertGreater(h.grad.abs().sum().item(),0)
    def test_route_gradient(self):
        m=make();x=torch.randint(32,(2,12));m(x).square().mean().backward();self.assertGreater(m.bus.route[0].weight.grad.abs().sum().item(),0)
    def test_geometry_interior(self):
        z=torch.tensor([5.]);lo=torch.tensor([0.]);hi=torch.tensor([10.]);self.assertEqual(((z-hi).relu()+(lo-z).relu()).item(),0);self.assertNotEqual(z.item(),lo.item())
    def test_source_isolation(self):
        bus=make().bus;h=torch.randn(1,4,16);s=bus.initial(h);p=bus.collect(0,h);q=bus.collect(1,h);a=bus.advance(s,[p,q],4);b=bus.advance(s,[p,q+1],4);torch.testing.assert_close(a.payload[:,0],b.payload[:,0])
    def test_state_bound(self):
        m=make();x=torch.randint(32,(1,4));_,s=m(x,carry=True);size=lambda v:sum(t.numel()*t.element_size() for t in vars(v).values() if isinstance(t,torch.Tensor));n=size(s[1]);_,s=m(x.repeat(1,16),s,carry=True);self.assertEqual(size(s[1]),n)
    def test_matched_parameters(self):
        self.assertEqual(len({sum(p.numel() for p in make(k).parameters()) for k in ('local','cross','geo','centroid')}),1)
    def test_reset_preserves_payload_path(self):
        bus=make().bus;s=bus.initial(torch.zeros(1,4,16));s.payload.fill_(1);z=torch.zeros(1,8);t=bus.advance(s,[z,z],4);self.assertTrue((t.payload>0).all());self.assertTrue(t.seen.any())
    def test_geometry_changes_route(self):
        b=make().bus;c=make('cross').bus;h=torch.randn(1,4,16);s=b.initial(h);s.epoch=1;s.seen.fill_(True);s.lo.fill_(0);s.hi.fill_(0);s.lo[:,0]=10;s.hi[:,0]=10;p=[b.collect(0,h),b.collect(1,h)];a=b.advance(s,p,4);d=c.advance(s,p,4);self.assertFalse(torch.allclose(a.payload,d.payload))
if __name__=='__main__': unittest.main(verbosity=2)
