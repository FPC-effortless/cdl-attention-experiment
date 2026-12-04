"""021/022 integration checks on original 021 DEV generator. No fitting."""
import unittest
import torch
import bridge021 as study

class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_all_arms_on_original_generator(self):
        b=study.data021.make_batch(10007,0,3,8,"train",1.0)
        self.assertEqual(len(b.model_inputs()),3)
        for arm in study.ARMS:
            with self.subTest(arm=arm):
                model=study.make(arm,10007)
                n=sum(p.numel() for p in model.parameters() if p.requires_grad)
                self.assertLessEqual(abs(n-24000),240)
                o=study.predict(model,b)
                self.assertEqual(tuple(o["values"].shape),(3,2,8))
                self.assertEqual(tuple(o["aggregate"].shape),(3,8))
                self.assertEqual(tuple(o["support"].shape),(3,2,8))
                loss=study.loss_for(model,b,0)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_dev_five_views_and_cost(self):
        for arm in ("021_attention","022_delta","022_additive","022_commutative"):
            with self.subTest(arm=arm):
                model=study.make(arm,10007).eval()
                panel=study.evaluate_dev(model,10007,"cpu",records=8,families=4)
                self.assertEqual(panel["split"],"dev")
                self.assertEqual(panel["families"],4)
                self.assertEqual(len(panel["views"]),5)
                self.assertTrue(0<=panel["strict_complete"]<=4)
                bench=study.timing(model,arm,10007,"cpu",records=8,repeats=3)
                self.assertTrue(0<bench["state_bytes"])
                self.assertTrue(bench["complete"]["p50_ms"]>0)

    def test_gold_target_cannot_modify_inference_inputs(self):
        b=study.data021.make_batch(10007,0,3,8,"train",0.0)
        inputs_before=tuple(x.clone() for x in b.model_inputs())
        model=study.make("022_commutative",10007).eval()
        with torch.no_grad():original=study.predict(model,b)["values"]
        b.values.fill_(7)
        b.contributors.fill_(0)
        with torch.no_grad():after=study.predict(model,b)["values"]
        for old,new in zip(inputs_before,b.model_inputs()):self.assertTrue(torch.equal(old,new))
        self.assertTrue(torch.equal(original,after))

if __name__=="__main__":unittest.main()
