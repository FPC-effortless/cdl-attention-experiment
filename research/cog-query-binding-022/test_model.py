"""Bounded engineering checks only; no science fit or oracle performance claim."""
import io
import unittest
import torch
from torch.nn import functional as F
from model import make_model

class Binder022Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self):
        g = torch.Generator().manual_seed(40)
        keys = torch.rand(3, 16, generator=g).argsort(-1)
        values = torch.randint(8, (3, 16), generator=g)
        query = torch.randint(1, 27, (3, 14), generator=g)
        query[1, -3:] = 0
        return keys, values, query

    def test_matching_and_shapes(self):
        model = make_model(27, 4107)
        self.assertLessEqual(abs(sum(p.numel() for p in model.parameters())-24000), 240)
        k,v,q=self.fixture()
        out=model(k,v,q)
        self.assertEqual(tuple(out['values'].shape), (3,2,8))
        self.assertEqual(tuple(out['support'].shape), (3,2,16))
        self.assertEqual(tuple(out['aggregate'].shape), (3,8))
        self.assertEqual(model.state_bytes(model.encode_prefix(k,v)[0]), 3*640)

    def test_address_ignores_value_and_streaming(self):
        k,v,q=self.fixture()
        model=make_model(27,4107)
        original=model._record_parts(k,v)[1]
        altered=model._record_parts(k,(v+1)%8)[1]
        self.assertTrue(torch.equal(original,altered))
        whole,_=model.encode_prefix(k,v)
        first,_=model.encode_prefix(k[:,:6],v[:,:6])
        rest,_=model.encode_prefix(k[:,6:],v[:,6:],first)
        for name in whole:
            torch.testing.assert_close(whole[name],rest[name],rtol=1e-5,atol=2e-6)
        saved={name:val.clone() for name,val in whole.items()}
        first_response=model.answer(whole,q)
        second_response=model.answer(whole,q)
        for name in saved: self.assertTrue(torch.equal(whole[name],saved[name]))
        for name in first_response: self.assertTrue(torch.equal(first_response[name],second_response[name]))

    def test_gradients_and_checkpoint(self):
        k,v,q=self.fixture()
        model=make_model(27,4107)
        result=model(k,v,q)
        loss=F.cross_entropy(result['values'].flatten(0,1),v[:,:2].flatten())
        loss+=F.cross_entropy(result['aggregate'],(v[:,:2].sum(-1))%8)
        loss+=F.cross_entropy(result['support'].flatten(0,1),torch.tensor([[0,1]]*3).flatten())
        loss.backward()
        for name,p in model.named_parameters():
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(torch.isfinite(p.grad).all(),name)
        buf=io.BytesIO()
        torch.save(model.state_dict(),buf)
        buf.seek(0)
        clone=make_model(27,4107)
        clone.load_state_dict(torch.load(buf,weights_only=True))
        for name in result:
            torch.testing.assert_close(result[name],clone(k,v,q)[name],rtol=0,atol=0)

    def test_padding_invariance(self):
        k,v,q=self.fixture()
        model=make_model(27,4107).eval()
        one=model(k,v,q)
        padded=model(k,v,F.pad(q,(0,17)))
        for name in one: torch.testing.assert_close(one[name],padded[name],rtol=1e-5,atol=2e-6)

if __name__ == '__main__': unittest.main()
