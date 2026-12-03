"""Execute the Triton kernel body in its CPU/NumPy interpreter, not on CUDA.

This checks indexing and recurrence semantics independently of GPU compilation.
It deliberately invokes the private kernel through the documented interpreter;
the public inference wrapper still rejects CPU devices and exposes no fallback.
"""
import os
os.environ['TRITON_INTERPRET'] = '1'

import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
import triton

from fused_forward import _delta_forward
from reference import serial_forward


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    if _delta_forward.__class__.__name__ != 'InterpretedFunction':
        raise RuntimeError('Expected the CPU interpreter; do not execute another backend')
    rows = []
    start = time.monotonic()
    shapes = ((1, 0, 3, 5), (2, 1, 3, 5), (1, 7, 24, 31),
              (2, 33, 24, 37), (2, 128, 24, 32), (1, 512, 24, 32))
    for case, (batch, length, keys, values) in enumerate(shapes):
        gen = torch.Generator().manual_seed(90950+case)
        k = F.normalize(torch.randn(batch, length, keys, generator=gen), dim=-1)
        q = F.normalize(torch.randn(batch, length, keys, generator=gen), dim=-1)
        v = torch.randn(batch, length, values, generator=gen)
        beta = torch.rand(batch, length, generator=gen)
        beta[:, ::3] = 0
        beta[:, 1::3] = 1
        initial = torch.randn(batch, keys, values, generator=gen)
        inputs = (k, v, q, beta, initial)
        originals = tuple(x.clone() for x in inputs)
        expected_y, expected_final = serial_forward(*inputs)
        for tile in (8, 16, 32, 64):
            output_guard = torch.full((v.numel()+64,), 31.25)
            state_guard = torch.full((initial.numel()+64,), 31.25)
            output = output_guard[32:-32].view_as(v)
            final = state_guard[32:-32].view_as(initial)
            output.fill_(float('nan')); final.fill_(float('nan'))
            _delta_forward[(batch, triton.cdiv(values, tile))](
                *inputs, output, final, LENGTH=length, KEYS=keys, VALUES=values,
                BLOCK_K=triton.next_power_of_2(keys), BLOCK_V=tile,
                num_warps=4, enable_fp_fusion=False)
            torch.testing.assert_close(output, expected_y, rtol=5e-4, atol=5e-4)
            torch.testing.assert_close(final, expected_final, rtol=5e-4, atol=5e-4)
            for now, old in zip(inputs, originals):
                torch.testing.assert_close(now, old, rtol=0, atol=0)
            for guard in (output_guard, state_guard):
                assert bool((guard[:32] == 31.25).all() and (guard[-32:] == 31.25).all())
            rows.append(dict(shape=[batch, length, keys, values], value_tile=tile,
                             output_max_abs=float((output-expected_y).abs().max()) if length else 0.,
                             state_max_abs=float((final-expected_final).abs().max()),
                             prefix_suffix_guards_unchanged=True, input_tensors_unchanged=True))
    here = Path(__file__).resolve().parent
    report = dict(passed=True, cases=rows, triton=triton.__version__, torch=torch.__version__,
                  interpreter_class=_delta_forward.__class__.__name__,
                  executed_backend='Triton CPU/NumPy interpreter',
                  cuda_kernel_executed=False, gpu_performance_measured=False,
                  optimizer_updates=0, elapsed_seconds=time.monotonic()-start,
                  sources={name:hashlib.sha256((here/name).read_bytes()).hexdigest()
                           for name in ('fused_forward.py', 'reference.py', 'interpreter_validate.py')})
    (here/'INTERPRETER_CHECKS.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(passed=True, cases=len(rows), cuda_kernel_executed=False,
                         max_output_error=max(r['output_max_abs'] for r in rows),
                         max_state_error=max(r['state_max_abs'] for r in rows))))


if __name__ == '__main__':
    run()
