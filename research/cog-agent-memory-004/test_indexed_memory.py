"""Engineering checks of a supplied-route memory operator, not agent evaluation."""
from pathlib import Path
import json
import time
import unittest

import torch
from indexed_memory import scan_indexed_memory, serial_indexed_memory, decode_indexed_memory_

ERRORS = {'forward': 0., 'state': 0., 'gradient': 0.}


def error(a, b):
    return float((a - b).abs().max()) if a.numel() else 0.


class IndexedMemoryChecks(unittest.TestCase):
    def test_decode_mutates_only_addressed_rows_and_matches_prefill(self):
        generator = torch.Generator().manual_seed(404007)
        initial = torch.randn(2, 7, 3, generator=generator, dtype=torch.float64)
        write = torch.tensor([[1, -1, 2, 1], [-1, 3, 3, -1]])
        read = torch.tensor([[[1, 0], [1, 2], [2, 6], [1, 2]],
                             [[0, 3], [3, 6], [3, 0], [3, 2]]])
        beta = torch.rand(2, 4, generator=generator, dtype=torch.float64)
        value = torch.randn(2, 4, 3, generator=generator, dtype=torch.float64)
        state = initial.clone(); pointer = state.data_ptr()
        with self.assertRaises(RuntimeError):
            decode_indexed_memory_(write[:, 0], read[:, 0], beta[:, 0], value[:, 0], state)
        with torch.no_grad():
            expected, expected_state = scan_indexed_memory(write, read, beta, value, initial)
            outputs = []
            for t in range(4):
                before = state.clone()
                result, returned = decode_indexed_memory_(write[:, t], read[:, t], beta[:, t], value[:, t], state)
                self.assertEqual(returned.data_ptr(), pointer)
                unchanged = torch.ones(2, 7, dtype=torch.bool)
                for b in range(2):
                    if write[b, t] >= 0: unchanged[b, write[b, t]] = False
                self.assertTrue(torch.equal(state[unchanged], before[unchanged]))
                outputs.append(result)
            self.assertTrue(torch.allclose(torch.stack(outputs, dim=1), expected, atol=1e-12, rtol=1e-12))
            self.assertTrue(torch.allclose(state, expected_state, atol=1e-12, rtol=1e-12))

    def test_hand_computed_update_isolation_and_inclusive_reads(self):
        initial = torch.tensor([[[2., 4.], [7., 9.], [11., 13.]]], dtype=torch.float64)
        write = torch.tensor([[-1, 0, 0, 2]])
        read = torch.tensor([[[0, 1], [0, 1], [0, 2], [2, 1]]])
        beta = torch.tensor([[.7, .5, 1., 0.]], dtype=torch.float64)
        values = torch.tensor([[[99., 99.], [6., 8.], [5., 1.], [99., 99.]]], dtype=torch.float64)
        expected = torch.tensor([[[[2., 4.], [7., 9.]], [[4., 6.], [7., 9.]],
                                  [[5., 1.], [11., 13.]], [[11., 13.], [7., 9.]]]], dtype=torch.float64)
        reads, final = scan_indexed_memory(write, read, beta, values, initial)
        self.assertTrue(torch.equal(reads, expected))
        self.assertTrue(torch.equal(final[0, 1:], initial[0, 1:]))
        self.assertTrue(torch.equal(initial[0, 0], torch.tensor([2., 4.], dtype=torch.float64)))

    def test_random_forward_and_all_continuous_gradients(self):
        generator = torch.Generator().manual_seed(404004)
        for t in (1, 4, 17, 33):
            for routing in ('random', 'one_slot', 'skip_some'):
                batch, slots, width, queries = 2, 5, 4, 3
                write = torch.randint(slots, (batch, t), generator=generator)
                if routing == 'one_slot': write.zero_()
                if routing == 'skip_some': write[:, ::2] = -1
                read = torch.randint(slots, (batch, t, queries), generator=generator)
                tensors = [torch.rand(batch, t, generator=generator, dtype=torch.float64),
                           torch.randn(batch, t, width, generator=generator, dtype=torch.float64),
                           torch.randn(batch, slots, width, generator=generator, dtype=torch.float64)]
                weights_r = torch.randn(batch, t, queries, width, generator=generator, dtype=torch.float64)
                weights_s = torch.randn(batch, slots, width, generator=generator, dtype=torch.float64)
                runs = []
                for fn in (serial_indexed_memory, scan_indexed_memory):
                    args = [x.clone().requires_grad_() for x in tensors]
                    result, state = fn(write, read, *args)
                    objective = (result * weights_r).sum() + (state * weights_s).sum()
                    grads = torch.autograd.grad(objective, args, allow_unused=True)
                    grads = [torch.zeros_like(x) if g is None else g for x, g in zip(args, grads)]
                    runs.append((result, state, grads))
                a, b = runs
                ERRORS['forward'] = max(ERRORS['forward'], error(a[0], b[0]))
                ERRORS['state'] = max(ERRORS['state'], error(a[1], b[1]))
                self.assertTrue(torch.allclose(a[0], b[0], atol=1e-11, rtol=1e-11))
                self.assertTrue(torch.allclose(a[1], b[1], atol=1e-11, rtol=1e-11))
                for ga, gb in zip(a[2], b[2]):
                    ERRORS['gradient'] = max(ERRORS['gradient'], error(ga, gb))
                    self.assertTrue(torch.allclose(ga, gb, atol=1e-10, rtol=1e-10))

    def test_finite_difference_gradients(self):
        write = torch.tensor([[1, 0, 1, -1]])
        read = torch.tensor([[[1, 0], [0, 1], [1, 0], [0, 1]]])
        generator = torch.Generator().manual_seed(404005)
        beta = (.2 + .6 * torch.rand(1, 4, generator=generator, dtype=torch.float64)).requires_grad_()
        values = torch.randn(1, 4, 2, generator=generator, dtype=torch.float64, requires_grad=True)
        initial = torch.randn(1, 3, 2, generator=generator, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda b, v, m: scan_indexed_memory(write, read, b, v, m),
                                                (beta, values, initial), eps=1e-6, atol=1e-5, rtol=1e-4))

    def test_empty_time_and_no_writes(self):
        initial = torch.randn(2, 7, 3, dtype=torch.float64)
        for t in (0, 9):
            write = torch.full((2, t), -1, dtype=torch.int64)
            read = torch.zeros(2, t, 2, dtype=torch.int64)
            beta = torch.ones(2, t, dtype=torch.float64)
            value = torch.randn(2, t, 3, dtype=torch.float64)
            result, final = scan_indexed_memory(write, read, beta, value, initial)
            self.assertTrue(torch.equal(final, initial))
            self.assertEqual(result.shape, (2, t, 2, 3))
            if t: self.assertTrue(torch.equal(result, initial[:, None, :1].expand(2, t, 2, 3)))

    def test_long_split_stream_and_last_unwritten_row(self):
        generator = torch.Generator().manual_seed(404006)
        batch, time_steps, slots, width, queries = 2, 4096, 64, 8, 3
        write = torch.randint(slots - 1, (batch, time_steps), generator=generator)
        write[:, ::7] = -1
        read = torch.randint(slots, (batch, time_steps, queries), generator=generator)
        beta = torch.rand(batch, time_steps, generator=generator, dtype=torch.float64)
        values = torch.randn(batch, time_steps, width, generator=generator, dtype=torch.float64)
        initial = torch.randn(batch, slots, width, generator=generator, dtype=torch.float64)
        with torch.no_grad():
            full, full_state = scan_indexed_memory(write, read, beta, values, initial)
            state = initial; pieces = []
            for start in range(0, time_steps, 137):
                sl = slice(start, start + 137)
                out, state = scan_indexed_memory(write[:, sl], read[:, sl], beta[:, sl], values[:, sl], state)
                pieces.append(out)
            self.assertTrue(torch.allclose(full, torch.cat(pieces, dim=1), atol=1e-11, rtol=1e-11))
            self.assertTrue(torch.allclose(full_state, state, atol=1e-11, rtol=1e-11))
            self.assertTrue(torch.equal(state[:, -1], initial[:, -1]))


if __name__ == '__main__':
    torch.set_num_threads(2)
    start = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(IndexedMemoryChecks))
    receipt = {'status': 'passed' if result.wasSuccessful() else 'failed', 'test_methods': result.testsRun,
               'random_forward_gradient_cases': 12, 'max_absolute_errors_fp64': ERRORS,
               'long_stream': {'batch': 2, 'steps_per_sequence': 4096, 'slots': 64,
                               'width': 8, 'reads_per_step': 3, 'chunk_steps': 137},
               'torch': str(torch.__version__), 'device': 'cpu', 'threads': torch.get_num_threads(),
               'seconds': time.monotonic() - start, 'training_updates': 0,
               'learned_routing': False, 'agent_task_evaluation': False}
    Path(__file__).with_name('INDEXED_MEMORY_CHECKS.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
