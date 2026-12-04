"""Engineering invariant tests for 022C and isolated 022A. No training."""
import io
import unittest
import torch
from torch.nn import functional as F
from model import make_model as make_delta
from ablation import make_model as make_additive
from commutative import make_model as make_commutative

class MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def fixture(self):
        g=torch.Generator().manual_seed(144)
        k=torch.rand(4,16,generator=g).argsort(-1)
        v=torch.randint(8,(4,16),generator=g)
        q=torch.randint(1,27,(4,11),generator=g)
        q[0,-2:]=0
        return k,v,q

    def test_parameter_size_and_shapes(self):
        k,v,q=self.fixture()
        for name,maker,bytes_expected in (
            ("022_delta",make_delta,640),
            ("022_additive",make_additive,640),
            ("022_commutative",make_commutative,512)):
            with self.subTest(name=name):
                m=maker(27,10007)
                self.assertLessEqual(abs(sum(p.numel() for p in m.parameters())-24000),240)
                out=m(k,v,q)
                self.assertEqual(tuple(out["values"].shape),(4,2,8))
                self.assertEqual(tuple(out["aggregate"].shape),(4,8))
                self.assertEqual(tuple(out["support"].shape),(4,2,16))
                self.assertEqual(m.state_bytes(m.encode_prefix(k,v)[0]),bytes_expected*4)

    def test_additive_exact_weight_match_single_write(self):
        k,v,_=self.fixture()
        delta,add=make_delta(27,11),make_additive(27,11)
        for name,p in delta.named_parameters():
            self.assertTrue(torch.equal(p,dict(add.named_parameters())[name]),name)
        d,_=delta.encode_prefix(k[:,:1],v[:,:1])
        a,_=add.encode_prefix(k[:,:1],v[:,:1])
        for name in d:
            torch.testing.assert_close(d[name],a[name],rtol=1e-6,atol=1e-6)
        d,_=delta.encode_prefix(k,v)
        a,_=add.encode_prefix(k,v)
        self.assertFalse(torch.allclose(d["matrix"],a["matrix"]))

    def test_commutative_and_additive_permutation(self):
        k,v,q=self.fixture()
        p=torch.tensor([7,2,1,15,0,9,8,6,3,4,5,10,11,12,13,14])
        for name,maker in (("022_additive",make_additive),("022_commutative",make_commutative)):
            with self.subTest(name=name):
                m=maker(27,10007)
                one,_=m.encode_prefix(k,v)
                two,_=m.encode_prefix(k[:,p],v[:,p])
                torch.testing.assert_close(one["matrix"],two["matrix"],rtol=1e-6,atol=2e-6)
                l1,l2=m.answer(one,q)["values"],m.answer(two,q)["values"]
                torch.testing.assert_close(l1,l2,rtol=1e-5,atol=2e-5)

    def test_commutative_value_invariant_keys(self):
        k,v,q=self.fixture()
        m=make_commutative(27,10007)
        one,_=m._parts(k,v)
        two,_=m._parts(k,(v+3)%8)
        self.assertTrue(torch.equal(one,two))

    def test_chunk_replay_and_readonly(self):
        k,v,q=self.fixture()
        for maker in (make_additive,make_commutative):
            m=maker(27,10007)
            whole,_=m.encode_prefix(k,v)
            first,_=m.encode_prefix(k[:,:8],v[:,:8])
            continued,_=m.encode_prefix(k[:,8:],v[:,8:],first)
            for field in whole:
                torch.testing.assert_close(whole[field],continued[field],rtol=1e-6,atol=2e-6)
            saved={name:t.clone() for name,t in whole.items()}
            one=m.answer(whole,q)
            for name in saved:self.assertTrue(torch.equal(saved[name],whole[name]))
            memory=io.BytesIO();torch.save(whole,memory);memory.seek(0)
            again=m.answer(torch.load(memory,weights_only=True),q)
            padded=m.answer(whole,F.pad(q,(0,7)))
            for name in one:
                torch.testing.assert_close(one[name],again[name],rtol=0,atol=0)
                torch.testing.assert_close(one[name],padded[name],rtol=1e-5,atol=2e-6)

    def test_gradients_and_regularizer(self):
        k,v,q=self.fixture()
        for maker in (make_additive,make_commutative):
            m=maker(27,10007)
            out=m(k,v,q)
            loss=F.cross_entropy(out["values"].reshape(-1,8),v[:,:2].reshape(-1))
            loss+=F.cross_entropy(out["aggregate"],v[:,:2].sum(-1)%8)
            loss+=.5*F.cross_entropy(out["support"].reshape(-1,16),torch.tensor([0,1]*4))
            if hasattr(m,"orthogonality_loss"):
                self.assertTrue(torch.isfinite(m.orthogonality_loss()))
                loss+=.01*m.orthogonality_loss()
            loss.backward()
            for name,p in m.named_parameters():
                self.assertIsNotNone(p.grad,name)
                self.assertTrue(torch.isfinite(p.grad).all(),name)

    def test_duplicate_key_is_not_replacement(self):
        k,v,_=self.fixture()
        m=make_commutative(27,10007)
        first,_=m.encode_prefix(k[:,:1],v[:,:1])
        new,_=m.encode_prefix(k[:,:1],(v[:,:1]+1)%8)
        joined,_=m.encode_prefix(k[:,:1],(v[:,:1]+1)%8,first)
        torch.testing.assert_close(joined["matrix"],first["matrix"]+new["matrix"],atol=1e-6,rtol=1e-6)
        self.assertFalse(torch.allclose(joined["matrix"],new["matrix"]))

if __name__=="__main__": unittest.main()
