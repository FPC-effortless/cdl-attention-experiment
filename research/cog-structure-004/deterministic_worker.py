"""Apply strict deterministic execution before loading the frozen diagnostic.

Only execution policy changes. The model, optimizer, inputs, tests and tolerances
are delegated to their existing pinned implementations without editing them.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys


CORPUS = '002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca'
REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['hardware', 'native', 'qualification'], required=True)
    parser.add_argument('--compiler-mode', choices=['default', 'no_contraction', 'aot_eager'], default='default')
    parser.add_argument('--validation-jsonl', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=['native', 'anisotropic', 'rotation'], default='native')
    parser.add_argument('--gain', choices=[0., .2], type=float, default=0.)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to overwrite evidence')
    if args.kind != 'hardware' and args.validation_jsonl is None:
        parser.error('Frozen validation JSONL is required')
    if args.arm == 'native' and args.gain != 0:
        parser.error('Native has no angle gain')

    # These are the frozen launch values and are applied before importing torch.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['OMP_NUM_THREADS'] = '2'
    os.environ['MKL_NUM_THREADS'] = '2'
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('CUDA initialized before the deterministic execution policy')
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_float32_matmul_precision('highest')
    from torch._inductor import config as inductor_config
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError('Strict deterministic execution was not applied')
    if inductor_config.deterministic is not True:
        raise RuntimeError('Inductor did not inherit strict deterministic execution')

    root = Path(__file__).resolve().parent
    args.output.parent.mkdir(parents=True, exist_ok=True)
    policy = {
        'schema_version': 1, 'kind': args.kind, 'compiler_mode': args.compiler_mode,
        'deterministic_algorithms': True, 'deterministic_warn_only': False,
        'inductor_deterministic': bool(inductor_config.deterministic),
        'policy_applied_before_cuda_initialization': not torch.cuda.is_initialized(),
        'torch': str(torch.__version__), 'wrapper_sha256': sha(Path(__file__)),
        'matmul_precision': torch.get_float32_matmul_precision(),
        'CUBLAS_WORKSPACE_CONFIG': os.environ['CUBLAS_WORKSPACE_CONFIG'],
        'OMP_NUM_THREADS': os.environ['OMP_NUM_THREADS'],
        'MKL_NUM_THREADS': os.environ['MKL_NUM_THREADS'],
        'architecture_optimizer_data_tolerances_changed': False,
    }
    policy_path = args.output.with_suffix('.execution-policy.json')
    with policy_path.open('x') as handle:
        json.dump(policy, handle, indent=2)
        handle.write('\n')

    if args.kind == 'hardware':
        cuda_available = torch.cuda.is_available()
        info = dict(policy, status='hardware_probe_complete',
                    gpu=torch.cuda.get_device_name(0) if cuda_available else None,
                    multi_processor_count=(torch.cuda.get_device_properties(0).multi_processor_count
                                           if cuda_available else None))
        args.output.write_text(json.dumps(info, indent=2) + '\n')
        return 0

    if sha(args.validation_jsonl) != CORPUS:
        raise ValueError('Pinned public fixture checksum mismatch')
    sys.path.insert(0, str(root))
    previous_argv = sys.argv
    if args.kind == 'native':
        native = importlib.import_module('native_isolation')
        try:
            sys.argv = [str(root / 'native_isolation.py'), '--validation-jsonl', str(args.validation_jsonl),
                        '--compiler-mode', args.compiler_mode, '--output', str(args.output)]
            return native.main()
        finally:
            sys.argv = previous_argv

    sys.path.insert(0, str(root.parent / 'cog-structure-003'))
    pf = importlib.import_module('preflight')
    original_compile = torch.compile

    def controlled_compile(fn=None, **kwargs):
        if 'backend' in kwargs or kwargs.get('options'):
            raise ValueError('Unexpected compiler policy in the frozen qualification gate')
        if args.compiler_mode == 'no_contraction':
            kwargs['options'] = {'emulate_precision_casts': True}
        elif args.compiler_mode == 'aot_eager':
            kwargs['backend'] = 'aot_eager'
        return original_compile(fn, **kwargs)

    try:
        torch.compile = controlled_compile
        sys.argv = [str(pf.__file__), '--arm', args.arm, '--gain', str(args.gain),
                    '--validation-jsonl', str(args.validation_jsonl), '--sha256', CORPUS,
                    '--corpus-revision', REVISION, '--batch', '4', '--length', '2048',
                    '--seed', '9301', '--lr', '0.0001', '--atol', '0.00001', '--rtol', '0.001',
                    '--delta-atol', '0.0000001', '--delta-rtol', '0.005', '--output', str(args.output)]
        return pf.main()
    finally:
        torch.compile = original_compile
        sys.argv = previous_argv


if __name__ == '__main__':
    sys.exit(main())
