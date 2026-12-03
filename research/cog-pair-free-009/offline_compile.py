"""Compile prepared kernels for sm75 without a GPU; never execute a kernel.

Offline compilation establishes syntax/code-generation success only. It does
not establish CUDA numerical correctness, runtime memory safety or performance.
"""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
from triton.compiler import ASTSource

from fused_forward import _delta_forward


HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    output = HERE/'offline_sm75'
    output.mkdir(exist_ok=True)
    compiler = get_ptxas(75).path
    rows = []
    signature = {name: '*fp32' for name in ('K', 'V', 'Q', 'Beta', 'Initial', 'Y', 'Final')}
    started = time.monotonic()
    for length, keys, values in ((1, 3, 5), (7, 24, 31), (33, 24, 37), (128, 24, 32), (512, 24, 32)):
        for tile in (8, 16, 32):
            stem = f't{length}_k{keys}_v{values}_tile{tile}'
            constants = dict(LENGTH=length, KEYS=keys, VALUES=values,
                             BLOCK_K=triton.next_power_of_2(keys), BLOCK_V=tile)
            source = ASTSource(_delta_forward, signature=signature, constexprs=constants)
            compiled = triton.compile(source, target=GPUTarget('cuda', 75, 32),
                                      options=dict(num_warps=4, enable_fp_fusion=False))
            ptx = output/(stem+'.ptx')
            cubin = output/(stem+'.cubin')
            ptx.write_text(compiled.asm['ptx'])
            cubin.write_bytes(compiled.asm['cubin'])
            # Repeat the compiler's exact assembler option family so its
            # register/spill diagnostics are preserved as inspectable evidence.
            checked = output/(stem+'.checked.cubin')
            assembled = subprocess.run([compiler, '-lineinfo', '--fmad=false', '-v',
                                        '--regAllocOptLevel=2', '--gpu-name=sm_75',
                                        str(ptx), '-o', str(checked)],
                                       check=True, text=True, capture_output=True)
            log = assembled.stdout + assembled.stderr
            (output/(stem+'.ptxas.log')).write_text(log)
            reg = re.search(r'Used\s+(\d+)\s+registers', log)
            spills = re.search(r'(\d+) bytes spill stores, (\d+) bytes spill loads', log)
            metadata = compiled.metadata._asdict()
            metadata['target'] = str(metadata['target'])
            rows.append(dict(constants=constants, num_warps=4, compiled=True,
                             physical_registers_per_thread=int(reg.group(1)) if reg else None,
                             spill_store_bytes=int(spills.group(1)) if spills else None,
                             spill_load_bytes=int(spills.group(2)) if spills else None,
                             metadata=metadata, ptx_sha256=sha(ptx), cubin_sha256=sha(cubin),
                             reassembled_cubin_sha256=sha(checked),
                             reassembled_cubin_identical=sha(cubin)==sha(checked)))
            checked.unlink()
    report = dict(passed=True, cases=rows, triton=triton.__version__,
                  torch=torch.__version__, cuda_device_available=torch.cuda.is_available(),
                  target=dict(backend='cuda', arch=75, warp_size=32),
                  ptxas_version=subprocess.run([compiler, '--version'], check=True,
                                               text=True, capture_output=True).stdout,
                  elapsed_seconds=time.monotonic()-started,
                  source_sha256=sha(HERE/'fused_forward.py'),
                  cuda_kernel_executed=False, cuda_numerical_correctness_verified=False,
                  gpu_performance_measured=False, optimizer_updates=0,
                  scope='offline sm75 compilation and assembler resource diagnostics only')
    (HERE/'OFFLINE_COMPILE.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(passed=True, compiled_cases=len(rows),
                         cuda_kernel_executed=False,
                         registers=sorted(set(row['physical_registers_per_thread'] for row in rows)),
                         max_spill_store_bytes=max(row['spill_store_bytes'] or 0 for row in rows),
                         max_spill_load_bytes=max(row['spill_load_bytes'] or 0 for row in rows))))


if __name__ == '__main__':
    run()
