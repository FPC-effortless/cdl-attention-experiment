"""Future CUDA correctness gate only; this script submits no external job."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from fused_forward import fused_forward
from reference import serial_forward


@torch.inference_mode()
def run(output, deadline=None):
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA device is required; no CPU fallback')
    import triton
    device = torch.device('cuda:0')
    rows = []
    start = time.monotonic()
    shapes = ((1, 0, 3, 5), (2, 1, 3, 5), (1, 7, 24, 31),
              (2, 33, 24, 37), (16, 128, 24, 32), (16, 512, 24, 32))
    for case, (batch, length, keys, values) in enumerate(shapes):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('CUDA correctness-gate budget exhausted')
        gen = torch.Generator(device=device).manual_seed(90900+case)
        k = F.normalize(torch.randn(batch, length, keys, generator=gen, device=device), dim=-1)
        q = F.normalize(torch.randn(batch, length, keys, generator=gen, device=device), dim=-1)
        v = torch.randn(batch, length, values, generator=gen, device=device)
        beta = torch.rand(batch, length, generator=gen, device=device)
        beta[:, ::3] = 0
        beta[:, 1::3] = 1
        initial = torch.randn(batch, keys, values, generator=gen, device=device)
        before = tuple(x.clone() for x in (k, v, q, beta, initial))
        expected_y, expected_final = serial_forward(k, v, q, beta, initial)
        for tile in (8, 16, 32):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError('CUDA correctness-gate budget exhausted')
            actual_y, actual_final = fused_forward(k, v, q, beta, initial, value_tile=tile)
            torch.cuda.synchronize(device)
            torch.testing.assert_close(actual_y, expected_y, rtol=5e-4, atol=5e-4)
            torch.testing.assert_close(actual_final, expected_final, rtol=5e-4, atol=5e-4)
            for now, old in zip((k, v, q, beta, initial), before):
                torch.testing.assert_close(now, old, rtol=0, atol=0)
            assert actual_final.data_ptr() != initial.data_ptr()
            assert actual_final.untyped_storage().nbytes() == initial.numel()*initial.element_size()
            rows.append(dict(shape=[batch, length, keys, values], value_tile=tile,
                             output_max_abs=float((actual_y-expected_y).abs().max()) if length else 0.,
                             state_max_abs=float((actual_final-expected_final).abs().max()),
                             state_logical_bytes=actual_final.numel()*actual_final.element_size(),
                             state_backing_bytes=actual_final.untyped_storage().nbytes()))
            if length > 1:
                split = length//2
                y0, s0 = fused_forward(*(x[:, :split].contiguous() for x in (k, v, q, beta)),
                                       initial, value_tile=tile)
                y1, s1 = fused_forward(*(x[:, split:].contiguous() for x in (k, v, q, beta)),
                                       s0, value_tile=tile)
                torch.testing.assert_close(torch.cat((y0, y1), 1), actual_y, rtol=5e-4, atol=5e-4)
                torch.testing.assert_close(s1, actual_final, rtol=5e-4, atol=5e-4)
    report = dict(passed=True, cases=rows, cuda_forward_validated=True,
                  cuda_backward_available=False, performance_benchmark=False,
                  elapsed_including_compilation_seconds=time.monotonic()-start,
                  torch=torch.__version__, triton=triton.__version__,
                  device=torch.cuda.get_device_name(device),
                  optimizer_updates=0, scientific_model_fits=0,
                  sources={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
                           for name in ('fused_forward.py', 'reference.py', 'gpu_validate.py')})
    Path(output).write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(passed=True, cases=len(rows), output=str(output))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.output)
