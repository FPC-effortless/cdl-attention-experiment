"""Compile only the frozen affine forward; retain the original eager backward.

This is an execution boundary, not a model or derivative change. All reused
functions retain their original code objects; the backward is the exact same
callable, including its once_differentiable decorator.
"""
import hashlib
from pathlib import Path
import types

import torch


POLICY = 'affine_forward_no_contraction_eager_backward'
CPU_POLICY = 'cpu_wiring_aot_eager_affine_forward_eager_backward'


def clone_with_binding(function, name, value):
    original = function.__globals__
    namespace = dict(original)
    namespace[name] = value
    changed = {key for key in namespace if namespace[key] is not original.get(key)}
    if changed != {name}:
        raise RuntimeError('Unexpected function-global substitution')
    cloned = types.FunctionType(function.__code__, namespace, function.__name__,
                                function.__defaults__, function.__closure__)
    cloned.__kwdefaults__ = function.__kwdefaults__
    cloned.__annotations__ = dict(function.__annotations__)
    cloned.__qualname__ = function.__qualname__
    cloned.__doc__ = function.__doc__
    return cloned


def make_policy(rt, backend='inductor'):
    if backend not in ('inductor', 'aot_eager'):
        raise ValueError('Only the GPU candidate and labeled CPU wiring backend are supported')
    original = {name: getattr(rt, name) for name in
                ('affine', 'ReverseScan', 'scan_affine', 'scalar_scan', 'paired_scan')}
    compiled_affine = torch.compile(original['affine'], backend=backend, fullgraph=True,
                                    **({'options': {'emulate_precision_casts': True}}
                                       if backend == 'inductor' else {}))
    forward = clone_with_binding(original['ReverseScan'].forward, 'affine', compiled_affine)
    boundary_class = type('CompiledAffineForward', (torch.autograd.Function,), {
        '__module__': __name__,
        'forward': staticmethod(forward),
        'backward': staticmethod(original['ReverseScan'].backward),
    })
    scan_affine = clone_with_binding(original['scan_affine'], 'ReverseScan', boundary_class)
    scalar_scan = clone_with_binding(original['scalar_scan'], 'scan_affine', scan_affine)
    paired_scan = clone_with_binding(original['paired_scan'], 'scan_affine', scan_affine)

    def identities():
        checks = {
            'forward_code_identity': boundary_class.forward.__code__ is original['ReverseScan'].forward.__code__,
            'forward_defaults_identity': boundary_class.forward.__defaults__ is original['ReverseScan'].forward.__defaults__,
            'forward_closure_identity': boundary_class.forward.__closure__ is original['ReverseScan'].forward.__closure__,
            'backward_callable_identity': boundary_class.backward is original['ReverseScan'].backward,
            'scan_affine_code_identity': scan_affine.__code__ is original['scan_affine'].__code__,
            'scalar_scan_code_identity': scalar_scan.__code__ is original['scalar_scan'].__code__,
            'paired_scan_code_identity': paired_scan.__code__ is original['paired_scan'].__code__,
            'original_forward_affine_global_unchanged': original['ReverseScan'].forward.__globals__['affine'] is original['affine'],
            'original_scan_class_global_unchanged': original['scan_affine'].__globals__['ReverseScan'] is original['ReverseScan'],
            'original_scalar_scan_global_unchanged': original['scalar_scan'].__globals__['scan_affine'] is original['scan_affine'],
            'original_paired_scan_global_unchanged': original['paired_scan'].__globals__['scan_affine'] is original['scan_affine'],
            'compiled_region_is_affine_only': boundary_class.forward.__globals__['affine'] is compiled_affine,
            'scalar_outer_is_python_clone': isinstance(scalar_scan, types.FunctionType) and scalar_scan.__code__ is rt.scalar_scan.__code__,
            'paired_outer_is_python_clone': isinstance(paired_scan, types.FunctionType) and paired_scan.__code__ is rt.paired_scan.__code__,
        }
        backward_body = original['ReverseScan'].backward
        while hasattr(backward_body, '__wrapped__'):
            backward_body = backward_body.__wrapped__
        checks['original_backward_affine_global_unchanged'] = backward_body.__globals__['affine'] is original['affine']
        if not all(checks.values()):
            raise RuntimeError('Forward-only execution boundary identity check failed')
        return checks

    result = {'policy': POLICY if backend == 'inductor' else CPU_POLICY,
              'backend': backend, 'compiled_affine': compiled_affine,
              'ReverseScan': boundary_class, 'scan_affine': scan_affine,
              'scalar_scan': scalar_scan, 'paired_scan': paired_scan,
              'original': original, 'identities': identities}
    result['identity_checks'] = identities()
    return result


def boundary_receipt(policy):
    return {'policy': policy['policy'], 'compiled_region': 'frozen runtime.affine forward only',
            'forward_backend': policy['backend'],
            'forward_options': {'emulate_precision_casts': True} if policy['backend'] == 'inductor' else {},
            'backward': 'exact original ReverseScan.backward callable, eager',
            'outer_scalar_and_paired_autograd': 'eager; original code objects with scan_affine binding only',
            'identity_checks': policy['identities'](),
            'architecture_derivative_optimizer_tolerances_changed': False}


def replay_capture(capture_path, native, policy, device='cuda'):
    """Replay real captured operands/cotangents without changing the backward."""
    from tensor_capture import restore_tensor
    capture_path = Path(capture_path)
    saved = torch.load(capture_path, map_location='cpu', weights_only=True)
    if saved.get('schema_version') != 2 or saved.get('corpus_sha256') != native.CORPUS:
        raise ValueError('Expected authenticated version-2 real-input capture')
    if saved.get('reverse') is not True or 'dy' not in saved or 'dlast' not in saved:
        raise ValueError('Expected the captured custom-backward operands and cotangents')
    for relative in ('cog-structure-003/preflight.py', 'cog-structure-002/runtime.py',
                     'cog-structure-001/structure.py', 'cog-lm-context-002-paired/tri_parent.py'):
        if saved.get('source_sha256', {}).get(relative) != native.pf.digest(native.ROOT / relative):
            raise ValueError('Capture source dependency differs: ' + relative)
    def run(function, explicit_zero=False):
        def restore(key, gradient=False):
            return restore_tensor(saved[key], saved['layouts'][key], device=device,
                                  dtype=torch.float32, requires_grad=gradient)
        z, a, s = restore('z', True), restore('a', True), restore('s', True)
        if explicit_zero:
            if s is not None:
                raise ValueError('Explicit-zero control requires an originally absent incoming state')
            s = z.new_zeros(z.shape[0], z.shape[-1]).requires_grad_(True)
        dy, dlast = restore('dy'), restore('dlast')
        y, last = function(z, a, s, True)
        inputs = (z, a) if s is None else (z, a, s)
        gradients = torch.autograd.grad((y, last), inputs, (dy, dlast))
        return native.pf.cpu_tree({'y': y, 'last': last, 'dz': gradients[0], 'da': gradients[1],
                                   'ds': None if s is None else gradients[2]})

    checks = {}
    captured_eager = None
    modes = [('captured_incoming_state', False)]
    if saved['s'] is None:
        modes.append(('equivalent_explicit_zero_state', True))
    for label, explicit_zero in modes:
        eager = run(native.rt.scalar_scan, explicit_zero)
        candidate = run(policy['scalar_scan'], explicit_zero)
        repeated = run(policy['scalar_scan'], explicit_zero)
        native.pf.compare(eager, candidate, label + '/candidate_vs_eager_exact', checks, 0, 0)
        native.pf.compare(candidate, repeated, label + '/candidate_repeat_exact', checks, 0, 0)
        if explicit_zero:
            native.pf.compare({key: captured_eager[key] for key in ('y', 'last', 'dz', 'da')},
                              {key: eager[key] for key in ('y', 'last', 'dz', 'da')},
                              'explicit_zero_vs_captured_absent_state_exact', checks, 0, 0)
        else:
            captured_eager = eager
    identities = policy['identities']()
    return {'status': 'diagnostic_complete', 'scope': 'fresh real-input forward-only execution replay',
            'qualification_passed': False, 'device': device, 'policy': policy['policy'],
            'capture_sha256': native.pf.digest(capture_path),
            'capture_provenance': {key: saved[key] for key in ('corpus_sha256', 'step', 'index', 'reverse', 'source_sha256')},
            'layout_scope': 'Original per-tensor strides and offsets; no inter-tensor alias or allocation-alignment claim',
            'incoming_state_present_in_capture': saved['s'] is not None,
            'ds_scope': 'Captured incoming state' if saved['s'] is not None else 'Equivalent explicit zero-state control; actual captured incoming state was absent',
            'checks': checks, 'parity': native.summarize_checks(checks),
            'backward_execution_audit': 'Exact original callable identity, original eager affine binding, and uncompiled outer functions; no runtime profiling claim',
            'identity_checks': identities,
            'boundary': boundary_receipt(policy)}
