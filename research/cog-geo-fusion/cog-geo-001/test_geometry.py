import unittest
import torch
from geometry import Envelope, route

class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.e = Envelope.empty(1, 2, 3)
        self.g = torch.tensor([0])
        self.a = torch.tensor([[1., 2., 3.]])
        self.b = torch.tensor([[3., 0., 5.]])
    def test_empty(self):
        self.assertTrue(torch.equal(self.e.marginal(self.a), torch.zeros(1,2)))
    def test_marginal_exact(self):
        e = self.e.write(self.a,self.g)
        n = e.write(self.b,self.g)
        torch.testing.assert_close(n.diversity()[:,0]-e.diversity()[:,0],e.marginal(self.b)[:,0])
    def test_order(self):
        a=self.e.write(self.a,self.g).write(self.b,self.g)
        b=self.e.write(self.b,self.g).write(self.a,self.g)
        torch.testing.assert_close(a.lo,b.lo); torch.testing.assert_close(a.hi,b.hi)
    def test_interior(self):
        e=self.e.write(self.a,self.g).write(self.b,self.g)
        z=.25*self.a+.75*self.b
        self.assertEqual(e.marginal(z)[0,0].item(),0.)
    def test_noninterference(self):
        e=self.e.write(self.a,self.g)
        n=e.write(self.b,torch.tensor([1]))
        torch.testing.assert_close(e.lo[:,0],n.lo[:,0]); torch.testing.assert_close(e.hi[:,0],n.hi[:,0])
    def test_replacement(self):
        e=self.e.write(self.a,self.g).write(self.b,self.g)
        n=e.write(self.a,self.g,reset=torch.tensor([True]))
        self.assertEqual(n.diversity()[0,0].item(),0.)
    def test_route(self):
        e=self.e.write(self.a,self.g)
        self.assertEqual(route(torch.tensor([[0.,0.]]),self.b,e).item(),1)
    def test_fixed_state(self):
        e=self.e
        for _ in range(100): e=e.write(self.a,self.g)
        self.assertEqual(e.lo.numel()+e.hi.numel(),12)
    def test_zero_cost_not_identity(self):
        e=self.e.write(self.a,self.g).write(self.b,self.g)
        z=(self.a+self.b)/2
        self.assertFalse(torch.equal(z,self.a)); self.assertFalse(torch.equal(z,self.b))
        self.assertEqual(e.marginal(z)[0,0].item(),0.)

if __name__=='__main__': unittest.main(verbosity=2)
