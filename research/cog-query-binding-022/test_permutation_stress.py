"""Permutation stress: operation invariance, not learned correctness."""
import unittest
import torch
from model import make_model as make_delta
from ablation import make_model as make_additive
from commutative import make_model as make_commutative

class PermutationStress(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_100_permutations_at_eight_and_sixteen_records(self):
        with torch.no_grad():
            for n in (8,16):
                g=torch.Generator().manual_seed(20261204+n)
                k=torch.rand(8,16,generator=g).argsort(-1)[:,:n]
                v=torch.randint(8,(8,n),generator=g)
                q=torch.randint(1,27,(8,10),generator=g)
                permutations=[torch.randperm(n,generator=g) for _ in range(100)]
                for name,make in (("delta",make_delta),("same_weight_additive",make_additive),
                                  ("compact_commutative",make_commutative)):
                    with self.subTest(records=n,model=name):
                        model=make(27,10007).eval()
                        base_state,_=model.encode_prefix(k,v)
                        base=model.answer(base_state,q)["values"]
                        invariant=0
                        for order in permutations:
                            state,_=model.encode_prefix(k[:,order],v[:,order])
                            answer=model.answer(state,q)["values"]
                            invariant+=int(torch.allclose(base,answer,rtol=1e-5,atol=2e-5))
                        if name=="delta":
                            self.assertLess(invariant,len(permutations),
                                            "Delta write must demonstrate order sensitivity")
                        else:
                            self.assertEqual(invariant,100,
                                             "Additive association should preserve outputs")

if __name__=="__main__":unittest.main()
