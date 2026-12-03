"""Prepared private009 CUDA operator study; no fitting or CUDA backward."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import time
import traceback

import torch
from torch.nn import functional as F

from fused_forward import fused_forward, _delta_forward
from gpu_validate import run as validate_fused

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NATIVE = Path(os.environ.get('COG009_NATIVE', str(ROOT/'recovered/evidence/cog040_native_sparse_impl/reference/cog040_lr_bridge/model.py')))
SERIAL = Path(os.environ.get('COG009_SERIAL', str(ROOT/'cog_pair_free_007/pair_free_delta.py')))
NATIVE_SHA = 'eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8'
SERIAL_SHA = 'a3c6efd8248c72d5c1853d15592a983648b6e3c11bd204591eeb33edf2f27622'
METHODS = ('native_chunk32', 'eager_serial', 'fused_serial_tile16')
KEYS, VALUES, DECODE_STEPS, WARMUPS, REPEATS = 24, 32, 128, 3, 5


class BudgetEnded(Exception):
    pass


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expired(deadline):
    if time.monotonic() >= deadline:
        raise BudgetEnded('Declared study budget exhausted')


def load(path, digest, name):
    if sha(path) != digest:
        raise ValueError(f'Unqualified reference source: {path.name}')
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def fixture(batch, length, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    k = F.normalize(torch.randn(batch, length, KEYS, generator=generator, device=device), dim=-1)
    q = F.normalize(torch.randn(batch, length, KEYS, generator=generator, device=device), dim=-1)
    v = torch.randn(batch, length, VALUES, generator=generator, device=device)
    beta = torch.rand(batch, length, generator=generator, device=device)
    initial = torch.randn(batch, KEYS, VALUES, generator=generator, device=device)
    return k, v, q, beta, initial


def prepare_events(inputs):
    # The B>1 temporal slices are not contiguous. Prepare the same layouts for
    # every method outside timing; record the excluded bytes/setup explicitly.
    k, v, q, beta, _ = inputs
    return [tuple(x[:, event:event+1].contiguous() for x in (k, v, q, beta))
            for event in range(k.shape[1])]


def execute(fn, inputs, mode, events=None, initial=None, collect=False):
    if mode == 'inference_prefill':
        return fn(*inputs)
    state = inputs[-1] if initial is None else initial
    outputs = [] if collect else None
    for event in events:
        y, state = fn(*event, state)
        if collect:
            outputs.append(y)
    return (torch.cat(outputs, 1) if collect else y), state


def difference(a, b):
    return float((a-b).abs().max()) if a.numel() else 0.


@torch.inference_mode()
def compile_and_first_call(functions, output, device, deadline):
    import triton
    rows = []
    for length in (1, 128, 512):
        expired(deadline)
        inputs = fixture(1, length, device, 909001+length)
        y = torch.empty_like(inputs[1])
        final = torch.empty_like(inputs[-1])
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        compiled = _delta_forward.warmup(*inputs, y, final,
            grid=(1, triton.cdiv(VALUES, 16)), LENGTH=length, KEYS=KEYS,
            VALUES=VALUES, BLOCK_K=triton.next_power_of_2(KEYS), BLOCK_V=16,
            num_warps=4, enable_fp_fusion=False)
        compile_seconds = time.perf_counter()-start
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(device)
        start = time.perf_counter(); begin.record()
        actual_y, actual_final = functions['fused_serial_tile16'](*inputs)
        end.record(); torch.cuda.synchronize(device)
        first_seconds = time.perf_counter()-start
        expected_y, expected_final = functions['eager_serial'](*inputs)
        torch.testing.assert_close(actual_y, expected_y, atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(actual_final, expected_final, atol=5e-4, rtol=5e-4)
        metadata = compiled.metadata._asdict()
        metadata['target'] = str(metadata['target'])
        rows.append(dict(length=length, batch=1, value_tile=16,
                         warmup_compile_or_cache_lookup_wall_seconds=compile_seconds,
                         first_execution_after_warmup_wall_seconds=first_seconds,
                         first_execution_cuda_elapsed_ms=begin.elapsed_time(end),
                         physical_registers=getattr(compiled, 'n_regs', None),
                         spill_metadata=getattr(compiled, 'n_spills', None),
                         compiler_metadata=metadata,
                         output_max_abs=difference(actual_y, expected_y),
                         state_max_abs=difference(actual_final, expected_final),
                         scope='setup/compilation/first-use; not a warmed performance comparison'))
        atomic(output/'COLD_START.json', dict(complete=False, cases=rows))
        del inputs, y, final, actual_y, actual_final, expected_y, expected_final, compiled
    result = dict(complete=True, cases=rows,
                  cache_directory=os.environ.get('TRITON_CACHE_DIR'),
                  cache_policy='fresh job-specific directory provided by launcher; first-use compiler/cache time included',
                  cuda_backward_available=False)
    atomic(output/'COLD_START.json', result)
    return result


@torch.inference_mode()
def workload_parity(functions, schedule, output, device, deadline):
    rows = []
    for group in schedule['workloads']:
        expired(deadline)
        inputs = fixture(group['batch'], group['events'], device, group['fixture_seed'])
        originals = tuple(x.clone() for x in inputs)
        events = prepare_events(inputs) if group['mode'] != 'inference_prefill' else None
        expected_y, expected_final = functions['native_chunk32'](*inputs)
        for name in METHODS:
            expired(deadline)
            y, final = execute(functions[name], inputs, group['mode'], events, collect=True)
            torch.testing.assert_close(y, expected_y, rtol=5e-4, atol=5e-4)
            torch.testing.assert_close(final, expected_final, rtol=5e-4, atol=5e-4)
            for now, old in zip(inputs, originals):
                torch.testing.assert_close(now, old, rtol=0, atol=0)
            rows.append(dict(workload=group['id'], method=name,
                             output_max_abs=difference(y, expected_y),
                             state_max_abs=difference(final, expected_final),
                             all_events_compared=True, input_tensors_unchanged=True))
            del y, final
        del inputs, originals, events, expected_y, expected_final
    result = dict(passed=True, cases=rows, exact_workloads_tested=len(schedule['workloads']),
                  no_timing_started=True, atol=5e-4, rtol=5e-4)
    atomic(output/'WORKLOAD_PARITY.json', result)
    return result


@torch.inference_mode()
def timed_trial(fn, inputs, mode, events, device):
    state = inputs[-1].clone() if mode != 'inference_prefill' else None
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter(); begin.record()
    y, final = execute(fn, inputs, mode, events, initial=state)
    end.record(); torch.cuda.synchronize(device)
    wall = time.perf_counter()-start
    result = dict(wall_seconds=wall, cuda_elapsed_ms=begin.elapsed_time(end),
                  allocated_baseline_bytes=baseline,
                  peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(device),
                  peak_increment_bytes=torch.cuda.max_memory_allocated(device)-baseline,
                  returned_state_logical_bytes=final.numel()*final.element_size(),
                  returned_state_backing_storage_bytes=final.untyped_storage().nbytes(),
                  retained_output_logical_bytes=y.numel()*y.element_size())
    del y, final, state
    torch.cuda.synchronize(device)
    return result


def summary(group, method, samples):
    recorded = [row for row in samples if row['phase'] == 'recorded' and row['method'] == method]
    if len(recorded) != REPEATS:
        raise ValueError('A completed cell requires all five recorded repetitions')
    wall = statistics.median(row['wall_seconds'] for row in recorded)
    result = dict(workload=group['id'], method=method, batch=group['batch'],
                  mode=group['mode'], events_per_batch_item=group['events'],
                  status='complete', warmups=WARMUPS, repeats=REPEATS, samples=recorded,
                  median_wall_seconds=wall,
                  median_cuda_elapsed_ms=statistics.median(row['cuda_elapsed_ms'] for row in recorded),
                  max_peak_allocated_cuda_bytes=max(row['peak_allocated_cuda_bytes'] for row in recorded),
                  max_peak_increment_bytes=max(row['peak_increment_bytes'] for row in recorded),
                  persistent_logical_state_bytes=group['batch']*KEYS*VALUES*4,
                  max_returned_state_backing_storage_bytes=max(row['returned_state_backing_storage_bytes'] for row in recorded),
                  scope='same dense recurrence; isolated inference operator; projections/routing excluded')
    if group['mode'] != 'inference_prefill':
        result['mean_batch_step_seconds_at_median'] = wall/DECODE_STEPS
        result['events_per_second_at_median'] = group['batch']*DECODE_STEPS/wall
    return result


def main(args):
    import triton
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('This experiment requires CUDA; no CPU fallback')
    if args.max_seconds <= 0:
        raise ValueError('Positive study budget required')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(device)
    native = load(NATIVE, NATIVE_SHA, 'cog009_frozen_native').delta
    serial = load(SERIAL, SERIAL_SHA, 'cog009_frozen_serial').serial_delta
    functions = dict(native_chunk32=native, eager_serial=serial,
                     fused_serial_tile16=lambda *xs: fused_forward(*xs, value_tile=16, num_warps=4))
    schedule = json.loads((HERE/'SCHEDULE.json').read_text())
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic(); deadline = start+args.max_seconds
    manifest = dict(study='cog-pair-free-009-operator-gpu', expected_cells=18,
                    methods=list(METHODS), keys=KEYS, values=VALUES, dtype='float32',
                    fixed_fused_value_tile=16, fixed_fused_num_warps=4,
                    schedule=schedule, schedule_sha256=sha(HERE/'SCHEDULE.json'),
                    warmups=WARMUPS, repeats=REPEATS, max_seconds=args.max_seconds,
                    references=dict(native=NATIVE_SHA, serial=SERIAL_SHA),
                    source_hashes={name:sha(HERE/name) for name in
                                   ('fused_forward.py', 'reference.py', 'gpu_validate.py', 'gpu_benchmark.py')},
                    runtime=dict(torch=torch.__version__, triton=triton.__version__, python=platform.python_version(),
                                 cuda=torch.version.cuda, device_name=torch.cuda.get_device_name(device),
                                 cpu_threads=2),
                    training_optimizer_updates=0, scientific_model_fits=0,
                    cuda_backward_available=False, performance_training_tested=False,
                    allocation_scope='allocated bytes, not reserved; increment subtracts live fixture/reset-state baseline',
                    decode_scope='128 carried steps; identical preprepared contiguous inputs and initial clone excluded; Python loop and per-call allocations included',
                    state_scope='actual backing storage retained by final returned state; not full-model footprint',
                    kernel_only_projections_and_route_generation_excluded=True)
    atomic(output/'MANIFEST.json', manifest)
    result = dict(manifest=manifest, phase='compilation_and_cold_start', complete=False,
                  cells=[], raw_trials=[], all_correctness_gates_passed=False)

    def persist():
        result['elapsed_seconds'] = time.monotonic()-start
        atomic(output/'RESULTS.json', result)

    persist()
    try:
        result['cold_start'] = compile_and_first_call(functions, output, device, deadline)
        result['phase'] = 'broad_correctness_gate'; persist()
        validate_fused(output/'FUSED_CORRECTNESS.json', deadline=deadline)
        result['phase'] = 'exact_workload_correctness_gate'; persist()
        result['workload_parity'] = workload_parity(functions, schedule, output, device, deadline)
        result['all_correctness_gates_passed'] = True
        result['phase'] = 'measurement'; persist()
        print(json.dumps(dict(phase='all_correctness_gates_passed', expected_cells=18)), flush=True)
        for group in schedule['workloads']:
            expired(deadline)
            gc.collect(); torch.cuda.empty_cache()
            inputs = fixture(group['batch'], group['events'], device, group['fixture_seed'])
            events = prepare_events(inputs) if group['mode'] != 'inference_prefill' else None
            prepared_bytes = (sum(x.numel()*x.element_size() for event in events for x in event)
                              if events else 0)
            # Logical byte count is not additional allocation: B1 views may
            # share storage. The per-trial baseline captures actual allocation.
            for trial in group['rounds']:
                for position, method in enumerate(trial['order']):
                    expired(deadline)
                    result['active_trial'] = dict(workload=group['id'], phase=trial['phase'],
                                                  round=trial['round'], order_position=position, method=method)
                    persist()
                    measured = timed_trial(functions[method], inputs, group['mode'], events, device)
                    row = dict(result['active_trial'], **measured,
                               prepared_decode_event_logical_bytes=prepared_bytes)
                    result['raw_trials'].append(row); persist()
            samples = [row for row in result['raw_trials'] if row['workload'] == group['id']]
            for method in METHODS:
                cell = summary(group, method, samples)
                result['cells'].append(cell)
                atomic(output/f"cell_{group['id']}_{method}.json", cell)
                print(json.dumps({k:v for k,v in cell.items() if k != 'samples'}), flush=True)
            del inputs, events
            result['active_trial'] = None; persist()
        result['complete'] = len(result['cells']) == 18 and len(result['raw_trials']) == 144
        result['phase'] = 'complete' if result['complete'] else 'incomplete'
    except BudgetEnded:
        result['phase'] = 'budget_stop'; result['complete'] = False
    except BaseException as error:
        result['phase'] = 'error'; result['complete'] = False
        result['error_type'] = type(error).__name__; result['error'] = str(error)
        traceback.print_exc(); raise
    finally:
        persist()
        print(json.dumps(dict(phase=result['phase'], complete=result['complete'],
                             cells=len(result['cells']), expected_cells=18,
                             elapsed_seconds=result['elapsed_seconds'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-seconds', type=float, default=690.)
    main(parser.parse_args())
