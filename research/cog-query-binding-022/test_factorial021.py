"""No-fit 021 query-composition/readout factorial checks and falsifiers."""
import unittest
import torch
from torch.nn import functional as F
import bridge021 as study
from factorial021 import make_control, RoleLocalEncoder

KINDS=("pooled_merged","role_split_only","direct_value_only","role_and_value")

class Factorial021Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def batch(self):
        return study.data021.make_batch(10007,4,4,8,"train",1.0)

    def test_exact_original_021_for_neutral_factorial(self):
        batch=self.batch()
        original=study.models021.make_model("cog",10007,study.data021.VOCAB_SIZE).eval()
        matched=make_control("pooled_merged",10007,study.data021.VOCAB_SIZE).eval()
        self.assertEqual(original.state_dict().keys(),matched.state_dict().keys())
        for k,x in original.state_dict().items():
            self.assertTrue(torch.equal(x,matched.state_dict()[k]),k)
        with torch.no_grad():
            old=study.predict(original,batch)
            new=study.predict(matched,batch)
            for name in ("values","aggregate","support"):
                torch.testing.assert_close(old[name],new[name],rtol=0,atol=0)

    def test_crossed_factorial_keeps_memory_and_budget(self):
        batch=self.batch()
        original=study.models021.make_model("cog",10007,study.data021.VOCAB_SIZE)
        source=original.encode_prefix(batch.k,batch.v)
        for kind in KINDS:
            with self.subTest(kind=kind):
                model=make_control(kind,10007,study.data021.VOCAB_SIZE)
                params=study.models021.parameter_count(model)
                self.assertLessEqual(abs(params-24000),240)
                other=model.encode_prefix(batch.k,batch.v)
                for name in source:
                    self.assertTrue(torch.equal(source[name],other[name]))
                result=study.predict(model,batch)
                self.assertEqual(tuple(result["values"].shape),(4,2,8))
                self.assertEqual(tuple(result["aggregate"].shape),(4,8))
                self.assertEqual(tuple(result["support"].shape),(4,2,8))
                loss=study.loss_for(model,batch,0)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                if model.role_split:
                    for p in model.query_encoder.role_gate.parameters():
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(torch.isfinite(p.grad).all())
                if model.direct_value:
                    for p in model.role_value_head.parameters():
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(torch.isfinite(p.grad).all())
                    # Not an inference-active parameter in direct-value modes.
                    self.assertIsNone(model.read.weight.grad)

    def test_role_encoder_ignores_padding(self):
        batch=self.batch()
        model=make_control("role_split_only",10007,study.data021.VOCAB_SIZE).eval()
        token=batch.tokens[:,:11]
        expanded=F.pad(token,(0,7))
        with torch.no_grad():
            base_pooled,base_roles=model.query_encoder.forward_with_roles(token)
            more_pooled,more_roles=model.query_encoder.forward_with_roles(expanded)
        torch.testing.assert_close(base_pooled,more_pooled,rtol=1e-5,atol=2e-6)
        torch.testing.assert_close(base_roles,more_roles,rtol=1e-5,atol=2e-6)

    def test_inference_does_not_use_gold_or_oracle(self):
        batch=self.batch()
        for kind in KINDS:
            model=make_control(kind,10007,study.data021.VOCAB_SIZE).eval()
            with torch.no_grad():
                before=study.predict(model,batch)
                old_tokens=batch.tokens.clone()
                old_keys=batch.k.clone()
                old_values=batch.v.clone()
                batch.contributors.fill_(0)
                batch.values.fill_(7)
                batch.label_mask.zero_()
                after=study.predict(model,batch)
            for name in before:
                self.assertTrue(torch.equal(before[name],after[name]),(kind,name))
            self.assertTrue(torch.equal(batch.tokens,old_tokens))
            self.assertTrue(torch.equal(batch.k,old_keys))
            self.assertTrue(torch.equal(batch.v,old_values))

if __name__=="__main__":unittest.main()
