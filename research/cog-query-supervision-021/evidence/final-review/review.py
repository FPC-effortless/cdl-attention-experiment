"""Independent, inference-only review of the exact COG-021 worker outputs.

Reads the immutable worker envelope; writes only to a separate review directory.
It reuses frozen model/data definitions but independently accumulates metrics.
No optimizer is constructed or advanced and no provider operation is performed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import random
import statistics
import sys
import time

import numpy as np
import torch

BASE = Path('/workspace/scratch/a350bffea894')
REPO_SOURCE = BASE / 'cog-research/research/cog-query-supervision-021'
BUNDLE = BASE / 'cog021_bundle'
FAMILIES = ('cog', 'delta', 'gru', 'attention')
FRACTIONS = (0.0, 0.05, 1.0)
SEEDS = (10007, 10009, 10037)
PANELS = ('test_seen', 'test_held_pairs', 'test_held_layouts', 'test_joint')
sys.path.insert(0, str(REPO_SOURCE))
from data import MAX_QUERY_LENGTH, PAD_ID, VOCAB_SIZE, make_family_batch
from models import make_model


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def verify_envelope(work):
    manifest = json.loads((work / 'EVIDENCE_SHA256.json').read_text())
    actual = set()
    for path in work.rglob('*'):
        if path.is_symlink():
            raise AssertionError('Symlink in original worker envelope')
        if path.is_file():
            actual.add(path.relative_to(work).as_posix())
    assert actual == set(manifest) | {'EVIDENCE_SHA256.json'}
    for name, expected in manifest.items():
        relative = PurePosixPath(name)
        assert not relative.is_absolute() and '..' not in relative.parts and str(relative) == name
        assert sha(work / name) == expected, name
    return manifest


def check_execution(work, build):
    execution = json.loads((work / 'evidence/execution.json').read_text())
    runtime = json.loads((work / 'evidence/runtime.json').read_text())
    admission = json.loads((work / 'evidence/admission.json').read_text())
    assert execution['status'] == 'processes_completed' and execution['training_started'] is True
    assert len(execution['shard_processes']) == 2
    assert all(p['status'] == 'completed' and p['returncode'] == 0 for p in execution['shard_processes'])
    assert runtime['gpu_count'] == 2 and len(runtime['gpu_names']) == 2
    assert all('T4' in name for name in runtime['gpu_names'])
    assert runtime['source_manifest_sha256'] == build['source_manifest_sha256']
    assert execution['job']['source_manifest'] == build['source_manifest']
    assert execution['job']['provider_seconds'] == 5400
    assert execution['job']['max_allocated_gpu_seconds'] == 10800
    assert 0 < execution['elapsed_seconds'] < 5400
    assert admission['status'] == 'passed' and admission['actual_cuda_calibration'] is True
    assert admission['training_fits'] == 36 and admission['calibration_updates_are_scientific_fits'] is False
    jobs = [(family, fraction, seed) for seed in SEEDS for fraction in FRACTIONS for family in FAMILIES]
    random.Random(21036).shuffle(jobs)
    calibrations = []
    for shard in range(2):
        expected = [list(job) for job in jobs[shard::2]]
        calibration = json.loads((work / f'evidence/calibration_{shard}/calibration.json').read_text())
        assert calibration['status'] == 'passed'
        assert calibration['engineering_only'] is True and calibration['scientific_fit_count'] == 0
        assert calibration['device'] == f'cuda:{shard}'
        assert calibration['planned_jobs'] == expected
        assert calibration['source'] == build['source_manifest']['files']
        assert calibration['training_steps'] == 2700 and calibration['planned_fit_count'] == 18
        assert calibration['engineering_optimizer_updates'] == 128
        assert set(calibration['families']) == set(FAMILIES)
        for row in calibration['families'].values():
            assert row['history_batch_size'] == 32 and row['warmup_updates'] == 8 and row['timed_updates'] == 24
            assert row['streaming_parity'] is True and row['peak_allocated_bytes'] > 0
            for field in ('seconds_per_update', 'measured_evaluation_replay_profile_checkpoint_seconds',
                          'cpu_cuda_forward_max_abs_error', 'cpu_cuda_gradient_max_abs_error'):
                assert math.isfinite(row[field]) and row[field] >= 0
        training = sum(calibration['families'][f]['seconds_per_update'] * 2700 for f, _, _ in expected)
        overhead = sum(calibration['families'][f]['measured_evaluation_replay_profile_checkpoint_seconds'] for f, _, _ in expected)
        required = 1.3 * (training + overhead) + 300
        assert math.isclose(training, calibration['estimated_training_seconds'], rel_tol=1e-10)
        assert math.isclose(overhead, calibration['estimated_evaluation_replay_profile_checkpoint_seconds'], rel_tol=1e-10)
        assert math.isclose(required, calibration['conservative_required_seconds'], rel_tol=1e-10)
        assert math.isclose(required, admission['required_seconds_by_shard'][shard], rel_tol=1e-10)
        assert required <= admission['remaining_process_budget_seconds']
        complete = json.loads((work / f'evidence/shard_{shard}/SHARD_COMPLETE.json').read_text())
        assert complete['completed'] == complete['planned'] == 18 and complete['engineering_only'] is False
        calibrations.append(calibration)
    return {'runtime': runtime, 'worker_elapsed_seconds': execution['elapsed_seconds'],
            'worker_window_allocated_gpu_seconds_upper_bound': 2 * execution['elapsed_seconds'],
            'billing_or_provider_startup_time_verified': False,
            'calibration_engineering_updates': 256,
            'admission': admission, 'calibrations': calibrations}


def finite_tensors(value):
    if isinstance(value, torch.Tensor):
        assert torch.isfinite(value).all()
    elif isinstance(value, dict):
        for item in value.values():
            finite_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            finite_tensors(item)


def check_checkpoint(path, row, expected_steps, expected_source):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    metadata = payload['metadata']
    for field in ('family', 'label_fraction', 'seed', 'initial_state_sha256', 'parameters', 'environment'):
        assert metadata[field] == row[field], (path.name, field)
    assert metadata['source'] == expected_source
    assert metadata['completed_steps'] == expected_steps
    assert metadata['engineering_only'] is False
    assert metadata['steps'] == 2700 and metadata['batch_size'] == 32
    if expected_steps == 2700:
        for field, value in metadata.items():
            assert row[field] == value, (path.name, field)
    state = payload['optimizer']['state']
    assert state
    steps = {float(item['step'].item() if isinstance(item['step'], torch.Tensor) else item['step'])
             for item in state.values()}
    assert steps == {float(expected_steps)}, (path.name, steps)
    finite_tensors(payload['model'])
    finite_tensors(state)
    return payload, {'checkpoint': path.name, 'sha256': sha(path), 'optimizer_state_entries': len(state),
                     'optimizer_steps': sorted(steps), 'all_model_optimizer_tensors_finite': True,
                     'metadata_matches_receipt': True}


@torch.inference_mode()
def independent_evaluate(model, seed):
    model.eval()
    output, diagnostics = {}, {}
    for records in (8, 16):
        for panel in PANELS:
            full, base, individual, aggregate, support = [], [], 0, 0, 0
            exact_by_view = [0] * 5
            digest = hashlib.sha256()
            for offset in range(0, 256, 32):
                chunk_success = []
                for view in range(5):
                    batch = make_family_batch(seed * 100000 + offset, 32, records, panel, view)
                    prediction = model(batch.k, batch.v, batch.tokens)
                    correct_values = prediction['values'].argmax(-1).eq(batch.values)
                    exact = correct_values.all(dim=1)
                    chunk_success.append(exact)
                    exact_by_view[view] += int(exact.sum())
                    individual += int(correct_values.sum())
                    aggregate += int(prediction['aggregate'].argmax(-1).eq(batch.aggregate).sum())
                    if view == 0:
                        base.extend(exact.tolist())
                        support += int(prediction['support'].argmax(-1).eq(batch.contributors).all(dim=1).sum())
                    for field in ('k', 'v', 'tokens', 'values', 'contributors'):
                        digest.update(field.encode())
                        digest.update(getattr(batch, field).contiguous().numpy().tobytes())
                full.extend(torch.stack(chunk_success, dim=0).all(dim=0).tolist())
            name = f'{records}_{panel}'
            output[name] = {'families': 256, 'views_per_family': 5, 'complete_families': sum(full),
                            'base_exact': sum(base), 'individual_correct': individual, 'individual_total': 2560,
                            'aggregate_correct': aggregate, 'aggregate_total': 1280,
                            'support_pair_correct_base': support, 'family_success': full, 'base_success': base,
                            'input_sha256': digest.hexdigest()}
            diagnostics[name] = {'exact_ordered_pair_correct_by_view': exact_by_view,
                                 'families_per_view': 256}
    return output, diagnostics


def differences(saved, replay):
    result = []
    assert set(saved) == set(replay)
    for panel in saved:
        for field, expected in saved[panel].items():
            actual = replay[panel][field]
            if expected != actual:
                item = {'panel': panel, 'field': field}
                if isinstance(expected, list):
                    assert len(actual) == len(expected)
                    item['changed_indices'] = [i for i, (a, b) in enumerate(zip(expected, actual)) if a != b]
                    item['gpu_true_count'] = sum(expected)
                    item['cpu_true_count'] = sum(actual)
                else:
                    item['gpu'] = expected
                    item['cpu'] = actual
                result.append(item)
    return result


def paired_bootstrap(a, b):
    difference = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    assert difference.shape == (3, 256)
    rng = np.random.default_rng(210036)
    sample = []
    for _ in range(2000):
        seeds = rng.integers(0, 3, size=3)
        means = []
        for seed in seeds:
            ids = rng.integers(0, 256, size=256)
            means.append(difference[seed, ids].mean())
        sample.append(np.mean(means))
    return {'mean_difference': float(difference.mean()), 'interval_95': np.quantile(sample, [.025, .975]).tolist(),
            'per_seed_difference': difference.mean(axis=1).tolist()}


def derive(results):
    panels = [f'{n}_{p}' for n in (8, 16) for p in PANELS]
    tables = []
    costs = []
    for family in FAMILIES:
        for fraction in FRACTIONS:
            fits = [results[(family, fraction, seed)] for seed in SEEDS]
            table = {'family': family, 'label_fraction': fraction, 'panels': {}}
            for panel in panels:
                counts = [r['evaluation'][panel]['complete_families'] for r in fits]
                table['panels'][panel] = {'complete_families_per_seed': counts, 'mean_fraction': sum(counts) / 768,
                                          'gate_all_seeds': all(c >= 251 for c in counts)}
            table['near_gate_all_seeds'] = table['panels']['8_test_seen']['gate_all_seeds']
            table['mean_training_wall_seconds_per_fit'] = statistics.mean(r['training_wall_seconds'] for r in fits)
            table['mean_training_compute_seconds_per_fit'] = statistics.mean(r['training_compute_seconds'] for r in fits)
            table['clipped_updates_per_seed'] = [r['clipped_updates'] for r in fits]
            table['terminal_loss_per_seed'] = []
            tables.append(table)
            for records in (8, 16):
                for batch in (1, 32):
                    profiles = [next(p for p in r['timing']['rows'] if p['records'] == records and p['batch_size'] == batch) for r in fits]
                    for p in profiles:
                        assert p['restore_logits_exact'] is True and p['repetitions'] == 15
                        for metric in ('prefill_ms', 'query_answer_ms', 'whole_request_ms'):
                            assert len(p['raw_ms'][metric]) == 15
                            assert all(math.isfinite(x) and x > 0 for x in p['raw_ms'][metric])
                            assert statistics.median(p['raw_ms'][metric]) == p['medians'][metric]
                    cost = {'family': family, 'label_fraction': fraction, 'records': records, 'batch_size': batch,
                            'total_parameters': fits[0]['parameters'], 'inference_active_parameters': fits[0]['inference_active_parameters'],
                            'logical_bytes_per_seed': [p['logical_bytes'] for p in profiles],
                            'backing_bytes_per_seed': [p['backing_bytes'] for p in profiles],
                            'serialized_bytes_per_seed': [p['serialized_bytes'] for p in profiles],
                            'warm_ms_per_seed_median': {m: [p['medians'][m] for p in profiles] for m in ('prefill_ms', 'query_answer_ms', 'whole_request_ms')},
                            'save_ms_per_seed_median': [statistics.median(p['save_ms']) for p in profiles],
                            'restore_ms_per_seed_median': [statistics.median(p['restore_ms']) for p in profiles]}
                    costs.append(cost)
    comparisons = []
    for family in FAMILIES:
        for higher, lower in ((.05, 0.), (1., .05), (1., 0.)):
            for panel in panels:
                a = [results[(family, higher, s)]['evaluation'][panel]['family_success'] for s in SEEDS]
                b = [results[(family, lower, s)]['evaluation'][panel]['family_success'] for s in SEEDS]
                comparisons.append({'kind': 'supervision', 'family': family, 'label_fraction': higher,
                                    'reference_label_fraction': lower, 'panel': panel, **paired_bootstrap(a, b)})
    for fraction in FRACTIONS:
        for baseline in ('delta', 'gru', 'attention'):
            for panel in panels:
                a = [results[('cog', fraction, s)]['evaluation'][panel]['family_success'] for s in SEEDS]
                b = [results[(baseline, fraction, s)]['evaluation'][panel]['family_success'] for s in SEEDS]
                comparisons.append({'kind': 'architecture', 'candidate': 'cog', 'baseline': baseline,
                                    'label_fraction': fraction, 'panel': panel, **paired_bootstrap(a, b)})
    return {'tables': tables, 'costs': costs, 'paired_comparisons': comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workdir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.workdir.resolve() or args.workdir.resolve() in args.output.resolve().parents:
        raise AssertionError('Review output must be outside immutable worker directory')
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    build = json.loads((BUNDLE / 'BUILD_RECEIPT.json').read_text())
    envelope = verify_envelope(args.workdir)
    for name, digest in build['source_manifest']['files'].items():
        assert sha(args.workdir / 'source' / name) == digest
        assert sha(REPO_SOURCE / name) == digest
    execution = check_execution(args.workdir, build)
    paths = sorted((args.workdir / 'evidence').glob('shard_*/*/result.json'))
    assert len(paths) == 36
    results, checkpoints, replay_results, view_diagnostics = {}, [], {}, {}
    for path in paths:
        row = json.loads(path.read_text())
        key = (row['family'], row['label_fraction'], row['seed'])
        assert key not in results
        assert row['status'] == 'completed' and row['engineering_only'] is False and row['replay_exact'] is True
        assert row['completed_steps'] == row['steps'] == 2700 and row['batch_size'] == 32
        assert row['history_exposures'] == 86400 and row['packed_record_presentations'] == 691200
        assert row['supplied_label_episodes'] == round(row['label_fraction'] * 86400)
        assert row['supplied_contributor_targets'] == 2 * row['supplied_label_episodes']
        assert row['environment']['device'] == f'cuda:{path.parents[1].name[-1]}'
        assert 'T4' in row['environment']['gpu']
        assert row['source'] == build['source_manifest']['files']
        assert sha(path.parent / 'terminal.pt') == row['checkpoint_sha256']
        model = make_model(row['family'], row['seed'], VOCAB_SIZE, PAD_ID, MAX_QUERY_LENGTH, 24000)
        terminal, terminal_check = check_checkpoint(path.parent / 'terminal.pt', row, 2700, build['source_manifest']['files'])
        intermediate, intermediate_check = check_checkpoint(path.parent / 'step_00900.pt', row, 900, build['source_manifest']['files'])
        assert len(terminal['optimizer']['state']) == len(list(model.parameters()))
        assert sum(p.numel() for p in model.parameters()) == row['parameters']
        model.load_state_dict(terminal['model'], strict=True)
        cpu, views = independent_evaluate(model, row['seed'])
        diffs = differences(row['evaluation'], cpu)
        identity = path.parent.name
        replay_results[identity] = {'family': row['family'], 'label_fraction': row['label_fraction'], 'seed': row['seed'],
                                    'all_outcome_fields_match': not diffs, 'differences': diffs, 'cpu_evaluation': cpu}
        view_diagnostics[identity] = views
        checkpoints.append({'fit': identity, 'terminal': terminal_check, 'intermediate': intermediate_check})
        results[key] = row
        write(args.output / 'CHECKPOINT_REVIEW.json', checkpoints)
        write(args.output / 'CPU_REPLAY.json', replay_results)
        write(args.output / 'CPU_VIEW_DIAGNOSTICS.json', view_diagnostics)
        print(json.dumps({'reviewed': len(results), 'fit': identity, 'outcome_differences': len(diffs)}), flush=True)
        del terminal, intermediate, model
    assert set(results) == {(f, a, s) for f in FAMILIES for a in FRACTIONS for s in SEEDS}
    for seed in SEEDS:
        rows = [r for (f, a, s), r in results.items() if s == seed]
        assert len({r['training_data_sha256'] for r in rows}) == 1
        for fraction in FRACTIONS:
            assert len({r['supervision_mask_sha256'] for r in rows if r['label_fraction'] == fraction}) == 1
        for family in FAMILIES:
            assert len({r['initial_state_sha256'] for r in rows if r['family'] == family}) == 1
        for panel in rows[0]['evaluation']:
            assert len({r['evaluation'][panel]['input_sha256'] for r in rows}) == 1
    derived = derive(results)
    write(args.output / 'INDEPENDENT_DERIVED.json', derived)
    final_envelope = verify_envelope(args.workdir)
    assert final_envelope == envelope
    summary = {'study': 'COG-QUERY-SUPERVISION-021', 'reviewed_at_utc': datetime.now(timezone.utc).isoformat(),
               'source_manifest_sha256': build['source_manifest_sha256'], 'worker_manifest_sha256': sha(args.workdir / 'EVIDENCE_SHA256.json'),
               'worker_envelope_members': len(envelope), 'original_worker_envelope_unchanged': True,
               'complete_fit_receipts': len(results), 'terminal_checkpoints_reviewed': 36, 'intermediate_checkpoints_reviewed': 36,
               'inference_only': True, 'optimizer_updates_performed': 0, 'scientific_training_fits_performed': 0,
               'full_replayed_panels': 36 * 8, 'replayed_counterfactual_families': 36 * 8 * 256,
               'replayed_views': 36 * 8 * 256 * 5, 'ordered_answer_predictions': 36 * 8 * 256 * 5 * 2,
               'fits_with_any_cpu_gpu_outcome_difference': sum(bool(v['differences']) for v in replay_results.values()),
               'runtime': {'python': sys.version, 'torch': str(torch.__version__), 'numpy': str(np.__version__), 'device': 'cpu'},
               'execution': execution, 'elapsed_review_seconds': time.monotonic() - started,
               'external_replication': False, 'remote_archive_custody_verified_by_this_review': False,
               'scope': 'Independent agent checkpoint/counter review using frozen model/data definitions; not an independent architecture reimplementation.'}
    write(args.output / 'REVIEW_SUMMARY.json', summary)
    print(json.dumps({k: summary[k] for k in ('complete_fit_receipts', 'fits_with_any_cpu_gpu_outcome_difference', 'elapsed_review_seconds')}), flush=True)


if __name__ == '__main__':
    main()
