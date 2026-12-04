"""Original-source 021 causal ablation parity checks. No optimizer updates."""
import unittest
import torch
import bridge021 as study
from cog021_controls import make_control

class SourceFaithfulControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def batch(self):
        return study.data021.make_batch(10007,1,batch_size=4,n_records=8,
                                        split="train",label_fraction=1.0)

    def test_control_has_bit_identical_original_init_and_forward_when_disabled(self):
        b=self.batch()
        seed=10007
        original=study.models021.make_model("cog",seed,study.data021.VOCAB_SIZE).eval()
        neutral=make_control("both",seed,study.data021.VOCAB_SIZE).eval()
        for name,weight in original.state_dict().items():
            self.assertTrue(torch.equal(weight,neutral.state_dict()[name]),name)
        # Turning both interventions OFF recovers original numerical computation.
        neutral.stable_address=False
        neutral.block.no_query_write=False
        with torch.no_grad():
            old=study.predict(original,b)
            current=study.predict(neutral,b)
        for field in old:
            torch.testing.assert_close(old[field],current[field],rtol=0,atol=0)

    def test_single_factor_controls_and_causal_key_invariance(self):
        b=self.batch()
        seed=10007
        for kind in ("no_query_write","stable_source_address","both"):
            with self.subTest(kind=kind):
                m=make_control(kind,seed,study.data021.VOCAB_SIZE)
                self.assertLessEqual(abs(study.models021.parameter_count(m)-24000),240)
                out=study.predict(m,b)
                self.assertEqual(tuple(out["values"].shape),(4,2,8))
                self.assertEqual(tuple(out["support"].shape),(4,2,8))
        stable=make_control("stable_source_address",seed,study.data021.VOCAB_SIZE)
        original_keys=stable._prefix_with_keys(b.k,b.v,None,True)[1]
        changed_keys=stable._prefix_with_keys(b.k,(b.v+1)%8,None,True)[1]
        self.assertTrue(torch.equal(original_keys,changed_keys))

    def test_controls_backpropagate_and_full_state_untouched(self):
        b=self.batch()
        for kind in ("no_query_write","stable_source_address","both"):
            m=make_control(kind,10007,study.data021.VOCAB_SIZE)
            prior=m.encode_prefix(b.k,b.v)
            saved={name:t.clone() for name,t in prior.items()}
            _=m.answer(prior,b.tokens)
            for name in prior:self.assertTrue(torch.equal(prior[name],saved[name]))
            loss=study.loss_for(m,b,0)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(any(p.grad is not None for p in m.parameters()))

if __name__=="__main__":unittest.main()
