import unittest
import torch
import run as r

class FakeBase:
    kinds = 'HH'
class FakeModel:
    base = FakeBase()

class ComponentTests(unittest.TestCase):
    def setUp(self):
        self.m = FakeModel()
        self.layers = [(torch.arange(2*128).reshape(2,128).float(),torch.arange(2*32*8).reshape(2,32,8).float()+i*1000) for i in range(2)]
        self.sides = [(torch.randn(2,8),torch.randn(2,8)) for _ in range(2)]
        self.state=((self.layers,torch.tensor([[1,2,3,4],[5,6,7,8]]),self.sides),torch.randn(2,64))

    def test_target_rows_preserve_every_other_coordinate(self):
        got=r.swap_component(self.m,self.state,'target_rows',[2,5])
        for original,changed in zip(self.layers,got[0][0]):
            self.assertTrue(torch.equal(original[0],changed[0]))
            self.assertTrue(torch.equal(original[1][:,[2,5]],changed[1].flip(0)[:,[2,5]]))
            other=[i for i in range(32) if i not in (2,5)]
            self.assertTrue(torch.equal(original[1][:,other],changed[1][:,other]))
        self.assertTrue(torch.equal(self.state[0][1],got[0][1]))
        self.assertTrue(torch.equal(self.state[1],got[1]))
        got[0][0][0][1].zero_()
        self.assertGreater(float(self.layers[0][1].sum()),0)

    def test_irrelevant_rows_preserve_target_and_background(self):
        got=r.swap_component(self.m,self.state,'other_rows',[2,5])
        for original,changed in zip(self.layers,got[0][0]):
            protected=[2,5]+list(range(8,32))
            self.assertTrue(torch.equal(original[1][:,protected],changed[1][:,protected]))
            other=[0,1,3,4,6,7]
            self.assertTrue(torch.equal(original[1].flip(0)[:,other],changed[1][:,other]))

    def test_background_preserves_protected(self):
        got=r.swap_component(self.m,self.state,'background',[2,5])
        for original,changed in zip(self.layers,got[0][0]):
            self.assertTrue(torch.equal(original[1][:,:8],changed[1][:,:8]))
            self.assertTrue(torch.equal(original[1].flip(0)[:,8:],changed[1][:,8:]))

    def test_component_swap_is_involution(self):
        for component in ('target_rows','other_rows','background','fast','side','context'):
            once=r.swap_component(self.m,self.state,component,[2,5]);twice=r.swap_component(self.m,once,component,[2,5])
            def flat(v):
                if torch.is_tensor(v):return [v]
                return [t for a in v for t in flat(a)]
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(flat(self.state),flat(twice))),component)

if __name__=='__main__':unittest.main()
