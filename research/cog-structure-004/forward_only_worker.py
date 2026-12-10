"""Strict deterministic worker for the explicit forward-only compilation boundary."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace


POLICY = 'affine_forward_no_contraction_eager_backward'
CORPUS = '002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca'
REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def load_pinned_sources(root):
    """Resolve project imports from the verified package, including safe-path mode.

    Python's safe-path mode deliberately omits the script directory. An ambient
    PYTHONPATH or working directory must never select a different diagnostic.
    Keep safe-path mode enabled and add only this explicitly verified source
    directory before either production import. Verify the entire dependency
    chain afterward, and reject conflicting preloaded project modules first.
    """
    root = Path(root).resolve()
    research = root.parent
    expected = {
        'native_isolation': (root / 'native_isolation.py', '822a910ca0b41578da02047e605abeca5b0680d655af21366cd923b9973e65b6'),
        'forward_only_policy': (root / 'forward_only_policy.py', '233c131fd044e598f379f5e5198ffc79a30b4f429ad0d0686463e06cec69585f'),
        'preflight': (research / 'cog-structure-003/preflight.py', '3aa7149129b68e0c1cb7b670a92ef2a98182c4581812f05ab1cba020e8d48e10'),
        'runtime': (research / 'cog-structure-002/runtime.py', '65a659058ab74a33dc27f54b0b46149365cf1bbf9949cb0c4dc6ae90f544db3d'),
        'structure': (research / 'cog-structure-001/structure.py', '86c668d62ce1aec114650f12b1db6819f9f497c85bc9c34cd7023992465f1106'),
        'scan_oracle': (root / 'scan_oracle.py', '7da38372c4ccb8527fd99a5b1f2d412d1d6c5a81c12357179cbc88e17e8a805e'),
        'tensor_capture': (root / 'tensor_capture.py', 'ce41373e6af443ea75c368cece6e2bd6ad0de0df18e192e70e6c334bdd5b8a33'),
        'structure_parent': (research / 'cog-lm-context-002-paired/tri_parent.py', '954590745aae2ed3f0305af002850b24b2f384256aa9c0d1ec09b4b2f686ce24'),
    }
    preloaded = {}
    for name, (path, digest) in expected.items():
        if not path.is_file() or sha(path) != digest:
            raise RuntimeError('Pinned source identity mismatch before import: ' + name)
        existing = sys.modules.get(name)
        preloaded[name] = existing is not None
        if existing is not None:
            origin = getattr(existing, '__file__', None)
            if origin is None or Path(origin).resolve() != path.resolve():
                raise RuntimeError('Conflicting preloaded project module: ' + name)
    sys.path.insert(0, str(root))
    native = importlib.import_module('native_isolation')
    policy_module = importlib.import_module('forward_only_policy')
    modules = {'native_isolation': native, 'forward_only_policy': policy_module,
               'preflight': native.pf, 'runtime': native.rt, 'structure': native.rt.ref,
               'scan_oracle': sys.modules['scan_oracle'], 'tensor_capture': sys.modules['tensor_capture'],
               'structure_parent': native.rt.ref.parent}
    origins = {}
    for name, module in modules.items():
        path, digest = expected[name]
        origin = getattr(module, '__file__', None)
        if origin is None or Path(origin).resolve() != path.resolve() or sha(Path(origin)) != digest:
            raise RuntimeError('Loaded project module does not match pinned source: ' + name)
        origins[name] = {'file': str(Path(origin).resolve()), 'sha256': digest,
                         'matches_pinned_source': True, 'preloaded': preloaded[name]}
    if (native.pf.rt is not native.rt
            or native.restore_tensor is not modules['tensor_capture'].restore_tensor
            or native.serial_scalar_scan is not modules['scan_oracle'].serial_scalar_scan):
        raise RuntimeError('Loaded diagnostic dependency bindings differ from verified modules')
    receipt = {'strategy': 'verified source directory precedes production imports; complete module origin/hash checks',
               'explicit_source_root': str(root), 'python_safe_path': bool(sys.flags.safe_path),
               'safe_path_setting_changed': False, 'modules': origins}
    return native, policy_module, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['hardware', 'source_check', 'native', 'replay', 'qualification'], required=True)
    parser.add_argument('--validation-jsonl', type=Path)
    parser.add_argument('--scan-capture', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices=['native', 'anisotropic', 'rotation'], default='native')
    parser.add_argument('--gain', type=float, choices=[0., .2], default=0.)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to overwrite evidence')
    if args.kind in ('native', 'qualification') and args.validation_jsonl is None:
        parser.error('Frozen validation JSONL required')
    if args.kind == 'replay' and args.scan_capture is None:
        parser.error('Fresh native real-input capture required')
    if args.arm == 'native' and args.gain != 0:
        parser.error('Native has no angle gain')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['OMP_NUM_THREADS'] = '2'
    os.environ['MKL_NUM_THREADS'] = '2'
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('CUDA initialized before strict deterministic policy')
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_float32_matmul_precision('highest')
    from torch._inductor import config as inductor_config
    if (not torch.are_deterministic_algorithms_enabled()
            or torch.is_deterministic_algorithms_warn_only_enabled()
            or inductor_config.deterministic is not True):
        raise RuntimeError('Strict deterministic policy was not applied')
    root = Path(__file__).resolve().parent
    execution = {
        'schema_version': 1, 'kind': args.kind, 'policy': POLICY,
        'deterministic_algorithms': True, 'deterministic_warn_only': False,
        'inductor_deterministic': bool(inductor_config.deterministic),
        'policy_applied_before_cuda_initialization': not torch.cuda.is_initialized(),
        'torch': str(torch.__version__), 'worker_sha256': sha(Path(__file__)),
        'policy_source_sha256': sha(root / 'forward_only_policy.py'),
        'architecture_derivative_optimizer_data_tolerances_changed': False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    policy_path = args.output.with_suffix('.execution-policy.json')
    with policy_path.open('x') as handle:
        json.dump(execution, handle, indent=2)
        handle.write('\n')
    if args.kind == 'hardware':
        available = torch.cuda.is_available()
        info = dict(execution, status='hardware_probe_complete',
                    gpu=torch.cuda.get_device_name(0) if available else None,
                    multi_processor_count=torch.cuda.get_device_properties(0).multi_processor_count if available else None)
        args.output.write_text(json.dumps(info, indent=2) + '\n')
        return 0

    native, policy_module, imports = load_pinned_sources(root)
    make_policy = policy_module.make_policy
    replay_capture = policy_module.replay_capture
    boundary_receipt = policy_module.boundary_receipt
    execution['source_imports'] = imports
    policy_path.write_text(json.dumps(execution, indent=2) + '\n')
    if args.kind == 'source_check':
        args.output.write_text(json.dumps(dict(execution, status='source_check_complete',
                                              gpu_execution_performed=False), indent=2) + '\n')
        return 0
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU fallback in the GPU candidate worker')
    torch._dynamo.config.suppress_errors = False
    policy = make_policy(native.rt, backend='inductor')
    execution['boundary'] = boundary_receipt(policy)
    policy_path.write_text(json.dumps(execution, indent=2) + '\n')
    if args.kind == 'replay':
        report = {'status': 'failed', 'scope': 'fresh real-input forward-only execution replay',
                  'policy': POLICY, 'qualification_passed': False}
        try:
            report.update(replay_capture(args.scan_capture, native, policy, device='cuda'))
        except Exception:
            report['error'] = traceback.format_exc()
        finally:
            report['execution_policy'] = execution
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        return 0 if report.get('status') == 'diagnostic_complete' and report.get('parity', {}).get('pass') is True else 1

    if sha(args.validation_jsonl) != CORPUS:
        raise ValueError('Pinned public fixture checksum mismatch')
    if args.kind == 'native':
        # Reuse run_native directly so the recorded policy label is truthful.
        # The original frozen CLI has a fixed enum, and is not repurposed here.
        run_args = SimpleNamespace(validation_jsonl=args.validation_jsonl, output=args.output,
                                   capture_call=0, scan_capture=None, compiler_mode=POLICY)
        report = {
            'status': 'failed', 'scope': 'native FP32 two-update isolation; forward-only compilation boundary; not admission',
            'qualification_passed': False, 'torch': str(torch.__version__),
            'corpus_revision': REVISION, 'corpus_sha256': CORPUS,
            'config': {'batch': 4, 'length': 2048, 'seed': 9301, 'scale': '17m', 'arm': 'native',
                       'lr': 1e-4, 'capture_call': 0, 'updates': 2, 'compiler_mode': POLICY},
            'tolerances': [native.ATOL, native.RTOL, native.DELTA_ATOL, native.DELTA_RTOL],
            'execution_environment': native.execution_environment(),
            'hardware': torch.cuda.get_device_name(0), 'execution_policy': execution,
            'source_sha256': {str(path.relative_to(native.ROOT)): native.pf.digest(path) for path in (
                Path(native.__file__).resolve(), root / 'scan_oracle.py', root / 'tensor_capture.py',
                native.ROOT / 'cog-structure-003/preflight.py', native.ROOT / 'cog-structure-002/runtime.py',
                native.ROOT / 'cog-structure-001/structure.py', native.ROOT / 'cog-lm-context-002-paired/tri_parent.py')},
        }
        original_selector = native.compile_scan

        def select_policy(mode='default'):
            if mode != POLICY:
                raise ValueError('Unexpected native compiler-policy selector')
            return policy['scalar_scan']

        try:
            native.compile_scan = select_policy
            native.run_native(run_args, report)
            report['execution_policy']['boundary'] = boundary_receipt(policy)
        except Exception:
            report['status'] = 'failed'
            report['error'] = traceback.format_exc()
        finally:
            native.compile_scan = original_selector
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        return 0 if report['status'] == 'diagnostic_complete' else 1

    pf = native.pf
    original_compile, previous_argv = torch.compile, sys.argv
    original_scalar, original_paired = native.rt.scalar_scan, native.rt.paired_scan

    def boundary_compile(fn=None, **kwargs):
        if kwargs != {'fullgraph': True}:
            raise ValueError('Unexpected options in the unchanged qualification compile call')
        if fn is original_scalar:
            return policy['scalar_scan']
        if fn is original_paired:
            return policy['paired_scan']
        raise ValueError('Unexpected compile target outside the explicit scan boundary')

    try:
        torch.compile = boundary_compile
        sys.argv = [str(pf.__file__), '--arm', args.arm, '--gain', str(args.gain),
                    '--validation-jsonl', str(args.validation_jsonl), '--sha256', CORPUS,
                    '--corpus-revision', REVISION, '--batch', '4', '--length', '2048',
                    '--seed', '9301', '--lr', '0.0001', '--atol', '0.00001', '--rtol', '0.001',
                    '--delta-atol', '0.0000001', '--delta-rtol', '0.005', '--output', str(args.output)]
        result = pf.main()
        execution['boundary_after_gate'] = boundary_receipt(policy)
        policy_path.write_text(json.dumps(execution, indent=2) + '\n')
        return result
    finally:
        torch.compile = original_compile
        native.rt.scalar_scan, native.rt.paired_scan = original_scalar, original_paired
        sys.argv = previous_argv


if __name__ == '__main__':
    sys.exit(main())
