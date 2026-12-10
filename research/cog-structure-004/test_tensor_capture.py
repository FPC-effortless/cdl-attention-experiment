"""CPU layout-replay unit tests; these do not qualify CUDA scan numerics."""

import copy
import unittest

import torch

from tensor_capture import capture_tensor, restore_tensor, tensor_metadata


class TensorCaptureTests(unittest.TestCase):
    def roundtrip(self, original, dtype=None, requires_grad=False):
        captured = capture_tensor(original)
        self.assertEqual(captured["values"].device.type, "cpu")
        self.assertFalse(captured["values"].requires_grad)
        self.assertTrue(captured["values"].is_contiguous())
        restored = restore_tensor(captured["values"], captured["metadata"],
                                  device="cpu", dtype=dtype, requires_grad=requires_grad)
        self.assertEqual(tuple(restored.shape), tuple(original.shape))
        self.assertEqual(restored.stride(), original.stride())
        self.assertEqual(restored.storage_offset(), original.storage_offset())
        torch.testing.assert_close(restored, original.to(restored.dtype), atol=0, rtol=0, equal_nan=True)
        return captured, restored

    def test_offset_holes_and_transpose(self):
        base = torch.arange(100., dtype=torch.float32)
        for source in (base[7:67:3].reshape(4, 5),
                       base[5:65].reshape(6, 10).t(),
                       base[3:99].reshape(8, 12)[::2, 1::3]):
            with self.subTest(stride=source.stride()):
                captured, replay = self.roundtrip(source)
                self.assertNotEqual(captured["values"].data_ptr(), source.data_ptr())
                self.assertNotEqual(replay.untyped_storage().data_ptr(), source.untyped_storage().data_ptr())

    def test_zero_stride_expansion_and_conflict(self):
        source = torch.arange(24., dtype=torch.float32).reshape(4, 6)[1:2, ::2].expand(5, 3)
        captured, replay = self.roundtrip(source)
        self.assertEqual(replay.stride()[0], 0)
        bad = captured["values"].clone()
        bad[2, 1] += 1
        with self.assertRaisesRegex(ValueError, "zero-stride"):
            restore_tensor(bad, captured["metadata"], device="cpu")

    def test_nonzero_internal_overlap_and_conflict(self):
        source = torch.arange(20., dtype=torch.float64).as_strided((3, 4), (2, 1), 3)
        captured, _ = self.roundtrip(source)
        bad = captured["values"].clone()
        bad[1, 0] += 1
        with self.assertRaisesRegex(ValueError, "overlapping"):
            restore_tensor(bad, captured["metadata"], device="cpu", dtype=torch.float32)

    def test_dtype_promotion_and_autograd_leaf(self):
        source = (torch.arange(24., requires_grad=True).reshape(4, 6) * 2)[1:, ::2]
        captured, replay = self.roundtrip(source, dtype=torch.float64, requires_grad=True)
        self.assertTrue(captured["metadata"]["requires_grad"])
        self.assertTrue(replay.is_leaf)
        self.assertEqual(replay.dtype, torch.float64)
        replay.square().sum().backward()
        torch.testing.assert_close(replay.grad, 2 * replay.detach(), atol=0, rtol=0)
        _, default = self.roundtrip(source)
        self.assertFalse(default.requires_grad)

    def test_expanded_autograd_leaf(self):
        source = torch.tensor([[2., 3.]], requires_grad=True).expand(4, 2)
        _, replay = self.roundtrip(source, requires_grad=True)
        self.assertTrue(replay.is_leaf)
        replay.square().sum().backward()
        torch.testing.assert_close(replay.grad, 2 * source.detach(), atol=0, rtol=0)

    def test_nonfinite_values_are_preserved_and_conflicts_remain_visible(self):
        source = torch.tensor([float("nan"), float("inf"), -0.]).expand(2, 3)
        captured, replay = self.roundtrip(source)
        self.assertTrue(bool(torch.signbit(replay[:, 2]).all()))
        bad = captured["values"].clone()
        bad[1, 2] = 0.
        with self.assertRaisesRegex(ValueError, "zero-stride"):
            restore_tensor(bad, captured["metadata"], device="cpu")

    def test_absent_scalar_and_empty(self):
        self.assertIsNone(tensor_metadata(None))
        self.assertIsNone(capture_tensor(None))
        self.assertIsNone(restore_tensor(None, None, device="cpu"))
        self.roundtrip(torch.tensor(7.))
        self.roundtrip(torch.empty(0).as_strided((0, 3), (7, 2), 4))
        with self.assertRaises(ValueError):
            restore_tensor(torch.tensor(1.), None, device="cpu")

    def test_reject_invalid_metadata_and_excessive_storage(self):
        source = torch.ones(2, 3)
        captured = capture_tensor(source)
        changes = ({"stride": [-1, 1]}, {"storage_offset": -1},
                   {"stride": [2**40, 1]}, {"stride": [True, 1]},
                   {"shape": [3, 2]}, {"dtype": "torch.float64"},
                   {"requires_grad": 1})
        for change in changes:
            with self.subTest(change=change):
                metadata = copy.deepcopy(captured["metadata"])
                metadata.update(change)
                with self.assertRaises(ValueError):
                    restore_tensor(captured["values"], metadata, device="cpu")
        with self.assertRaises(ValueError):
            restore_tensor(torch.ones(2, dtype=torch.int64),
                           tensor_metadata(torch.ones(2, dtype=torch.int64)),
                           device="cpu", requires_grad=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
