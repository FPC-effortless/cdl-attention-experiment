"""Checkpoint-backed, unchanged-control CPU qualification and interleaved timing.

Never writes into COG-EFFICIENCY-001 or mutates its model module. Output paths
must be new, and exploratory smoke runs are explicitly marked as such.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cog-efficiency-001'))
import benchmark as parent
from checks import check_model, compact_clone, storage_stats, _equal, _compare
from optimized_runtime import make_variant


def sha_tensor(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state_compare(reference, candidate):
    """Separate structural/state parity from logits; do not hide worst leaves."""
    errors = []
    exact = _equal(reference, candidate)
    def walk(a, b):
        if isinstance(a, torch.Tensor):
            if not isinstance(b, torch.Tensor) or a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError('State tensor structure mismatch')
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError('Nonfinite state')
            errors.append(float((a - b).abs().max()) if a.numel() else 0.0)
        elif type(a) is not type(b):
            raise ValueError('State container mismatch')
        elif isinstance(a, (tuple, list)):
            if len(a) != len(b):
                raise ValueError('State length mismatch')
            for x, y in zip(a, b):
                walk(x, y)
        elif isinstance(a, dict):
            if a.keys() != b.keys():
                raise ValueError('State keys mismatch')
            for key in a:
                walk(a[key], b[key])
        elif a != b:
            raise ValueError('Non-tensor state differs')
    try:
        walk(reference, candidate)
        worst = max(errors, default=0.0)
        return {'passed': worst <= 2e-4, 'exact': exact,
                'max_abs_error': worst, 'tensor_leaves': len(errors)}
    except ValueError as e:
        return {'passed': False, 'exact': False, 'error': str(e)}


def continuation(model, following, state):
    logits = []
    for token in following.split(1, 1):
        z, state = model(token, state, carry=True)
        logits.append(z)
    return torch.cat(logits, 1), state


def greedy_tokens(model, last_logits, state, count=32):
    """A separate generation agreement gate; generation is not timed."""
    generated = []
    for _ in range(count):
        token = last_logits[:, -1:].argmax(-1)
        generated.append(token)
        last_logits, state = model(token, state, carry=True)
    return torch.cat(generated, 1)


def persisted_continuation(model, state, following):
    """Require exact one-token resume, in addition to the parent's grouped gate."""
    with tempfile.TemporaryDirectory() as temp:
        grouped = parent.persistence(model, state, following[:, :8], temp)
        restored = torch.load(Path(temp) / 'session.pt', map_location='cpu', weights_only=True)
        expected, expected_state = continuation(model, following, state)
        actual, actual_state = continuation(model, following, restored)
        return {'passed': grouped['passed'] and torch.equal(expected, actual)
                and _equal(expected_state, actual_state),
                'single_token_logits_exact': torch.equal(expected, actual),
                'single_token_states_exact': _equal(expected_state, actual_state),
                'single_token_count': following.shape[1], **{f'grouped_{k}': v for k, v in grouped.items()}}


def model_trajectory(model, x, following):
    z, state = model(x, carry=True)
    prefill = state
    snapshot = compact_clone(state)
    def by_layer(s):
        return [{'layer': i, 'kind': type(layer.mix).__name__, **storage_stats(value)}
                for i, (layer, value) in enumerate(zip(model.layers, s))]
    layers_before = by_layer(state)
    before = storage_stats(state)
    first, state = model(following[:, :1], state, carry=True)
    after_one = storage_stats(state)
    layers_one = by_layer(state)
    if following.shape[1] > 1:
        tail, state = continuation(model, following[:, 1:], state)
        dec = torch.cat((first, tail), 1)
    else:
        dec = first
    return {'full': z, 'prefill_state': prefill, 'decode': dec, 'final_state': state,
            'prefill_state_unchanged_through_decode': _equal(snapshot, prefill),
            'layer_storage': {'after_prefill': layers_before, 'after_one_decode': layers_one,
                              'after_32_decode': by_layer(state)},
            'storage': {'after_prefill': before, 'after_one_decode': after_one,
                        'after_32_decode': storage_stats(state)}}


def qualify_context(models, ids, context, out, seed):
    x, following, resume = ids[:, :context], ids[:, context:context+32], ids[:, context+32:]
    records = {}
    for arm in ['liquid', 'gru', 'gqa']:
        original_key = arm + '-original'
        original = models[original_key]
        ref = model_trajectory(original, x, following)
        ref_chunk, ref_chunk_state = parent.chunk_prefill(original, x, 256)
        record = {'entry': original_key, 'seed': seed, 'context': context,
                  'storage': ref['storage'], 'input_sha256': sha_tensor(ids),
                  'layer_storage': ref['layer_storage'],
                  'caller_state_unchanged': ref['prefill_state_unchanged_through_decode'],
                  'chunk_vs_full': _compare(ref['full'][:, -1:], ref_chunk[:, -1:]),
                  'persistence': persisted_continuation(original, ref['final_state'], resume)}
        with tempfile.TemporaryDirectory() as temp:
            record['prefill_persistence'] = parent.persistence(original, ref['prefill_state'], following[:, :8], temp)
        record['passed'] = record['chunk_vs_full']['passed'] and record['persistence']['passed']
        record['passed'] = record['passed'] and record['prefill_persistence']['passed'] and record['caller_state_unchanged']
        records[original_key] = record
        if arm != 'liquid':
            del ref, ref_chunk, ref_chunk_state
            continue
        reference_greedy = greedy_tokens(original, ref['full'][:, -1:], ref['prefill_state'])
        reference_chunk_decode, _ = continuation(original, following, ref_chunk_state)
        for name, model in models.items():
            if not name.startswith('liquid-') or name == original_key:
                continue
            candidate = model_trajectory(model, x, following)
            chunk, chunk_state = parent.chunk_prefill(model, x, 256)
            chunk_decode, _ = continuation(model, following, chunk_state)
            candidate_from_original, _ = continuation(model, following, ref['prefill_state'])
            original_from_candidate, _ = continuation(original, following, candidate['prefill_state'])
            snapshot = compact_clone(candidate['prefill_state'])
            _ = model(following[:, :1], candidate['prefill_state'], carry=True)
            ownership = _equal(snapshot, candidate['prefill_state']) and candidate['prefill_state_unchanged_through_decode']
            comparisons = {
                'full_logits': _compare(ref['full'], candidate['full']),
                'chunk_last_logits': _compare(ref_chunk[:, -1:], chunk[:, -1:]),
                'candidate_chunk_vs_full': _compare(candidate['full'][:, -1:], chunk[:, -1:]),
                'chunk_state': state_compare(ref_chunk_state, chunk_state),
                'chunk_continuation': _compare(reference_chunk_decode, chunk_decode),
                'candidate_chunk_vs_full_continuation': _compare(candidate['decode'], chunk_decode),
                'decode_32_logits': _compare(ref['decode'], candidate['decode']),
                'prefill_state': state_compare(ref['prefill_state'], candidate['prefill_state']),
                'final_state': state_compare(ref['final_state'], candidate['final_state']),
                'candidate_resumes_original_state': _compare(ref['decode'], candidate_from_original),
                'original_resumes_candidate_state': _compare(ref['decode'], original_from_candidate),
            }
            exact = torch.equal(ref['full'], candidate['full']) and torch.equal(ref['decode'], candidate['decode']) \
                and _equal(ref['prefill_state'], candidate['prefill_state']) and _equal(ref['final_state'], candidate['final_state'])
            persistence = persisted_continuation(model, candidate['final_state'], resume)
            with tempfile.TemporaryDirectory() as temp:
                prefill_persistence = parent.persistence(model, candidate['prefill_state'], following[:, :8], temp)
            candidate_greedy = greedy_tokens(model, candidate['full'][:, -1:], candidate['prefill_state'])
            greedy_exact = torch.equal(reference_greedy, candidate_greedy)
            record = {'entry': name, 'seed': seed, 'context': context,
                      'input_sha256': sha_tensor(ids), 'comparisons': comparisons,
                      'all_reference_values_exact': bool(exact),
                      'caller_state_unchanged': bool(ownership),
                      'greedy_32_tokens_exact': bool(greedy_exact),
                      'greedy_reference_sha256': sha_tensor(reference_greedy),
                      'greedy_candidate_sha256': sha_tensor(candidate_greedy),
                      'prefill_persistence': prefill_persistence,
                      'storage': candidate['storage'], 'persistence': persistence}
            record['layer_storage'] = candidate['layer_storage']
            compact_storage = all(st['logical_bytes'] == st['unique_storage_bytes']
                                  for st in candidate['storage'].values())
            record['storage_is_compact'] = compact_storage
            record['passed'] = all(v['passed'] for v in comparisons.values()) and persistence['passed'] \
                and prefill_persistence['passed'] and ownership and compact_storage and greedy_exact \
                and (exact or name != 'liquid-compact')
            records[name] = record
            del candidate, chunk, chunk_state, snapshot
        del ref, ref_chunk, ref_chunk_state
    parent.write_json(out / 'context_checks' / f'{seed}-{context}.json', records)
    print(json.dumps({'event': 'context_qualification', 'seed': seed, 'context': context,
                      'passed': all(r['passed'] for r in records.values()),
                      'decode_errors': {k: v.get('comparisons', {}).get('decode_32_logits', {}).get('max_abs_error')
                                        for k, v in records.items()}}), flush=True)
    return records


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    p = json.loads((HERE / 'protocol.json').read_text())
    if args.smoke:
        p.update(seeds=[17], contexts=[128, 1024], warmups=1, repetitions=2,
                 run_kind='exploratory_smoke_not_primary')
    else:
        p['run_kind'] = 'primary'
    parent.configure(p)
    parent.write_json(args.out / 'protocol.json', p)
    parent.write_json(args.out / 'environment.json', parent.metadata())
    archive = HERE.parent / 'cog-efficiency-001/results/COG_EFFICIENCY_001_EVIDENCE.zip'
    if parent.sha(archive) != p['original_evidence_sha256']:
        raise ValueError('Original evidence archive changed')
    with zipfile.ZipFile(archive) as saved:
        original_timing_hash = hashlib.sha256(saved.read('results/timings.jsonl')).hexdigest()
    if original_timing_hash != p['original_timings_sha256']:
        raise ValueError('Original timing evidence changed')
    parent.write_json(args.out / 'original_evidence_verification.json', {
        'passed': True, 'original_archive_sha256': parent.sha(archive),
        'original_timings_sha256': original_timing_hash})
    preserved = json.loads((HERE / 'preserved_parent_files.json').read_text())['sha256']
    if preserved != {path: parent.sha(HERE.parent.parent / path) for path in preserved}:
        raise ValueError('Preserved parent source/evidence changed')
    code_hashes = {str(path.relative_to(HERE.parent.parent)): parent.sha(path)
                   for path in [HERE / 'run_study.py', HERE / 'protocol.json',
                                HERE / 'optimized_runtime.py',
                                HERE / 'preserved_parent_files.json',
                                HERE.parent / 'cog-efficiency-001' / 'checks.py',
                                HERE.parent / 'cog-efficiency-001' / 'benchmark.py',
                                HERE.parent / 'cog-liquid-001' / 'model.py']}
    parent.write_json(args.out / 'code_hashes.json', code_hashes)
    for relative in code_hashes:
        destination = args.out / 'source' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE.parent.parent / relative, destination)
    data = args.artifacts / 'nano-shared-corpus'
    hashes = parent.corpus_hashes(data)
    parent.write_json(args.out / 'corpus_hashes.json', hashes)
    valid = np.memmap(data / 'valid.bin', mode='r', dtype='<u2')
    provenance, checkpoints, contexts, construction = {}, {}, {}, {}
    order = random.Random(p['order_seed'])
    started = time.perf_counter()
    rows = 0
    all_passed = True
    for seed in p['seeds']:
        models = {}
        for arm in p['model_arms']:
            folder = args.artifacts / f'nano-{arm}-{seed}'
            prov = parent.verify_checkpoint(folder, hashes)
            if prov['identity']['config']['arm'] != arm or prov['identity']['seed'] != seed:
                raise ValueError('Checkpoint folder arm/seed identity mismatch')
            provenance[f'{arm}-{seed}'] = prov
            model = parent.load_model(folder, prov)
            models[arm + '-original'] = model
            if arm == 'liquid':
                for variant in ['compact', 'recurrence', 'conv', 'combined']:
                    start = time.perf_counter_ns()
                    models[arm + '-' + variant] = make_variant(model, variant)
                    construction[f'{arm}-{variant}-{seed}'] = (time.perf_counter_ns() - start) / 1e6
        parent.write_json(args.out / 'provenance.json', provenance)
        for name, model in models.items():
            with tempfile.TemporaryDirectory() as temp, torch.inference_mode():
                result = check_model(model, parent.prompt(valid, seed, 273, 32), temp)
            checkpoints[f'{name}-{seed}'] = result
            all_passed = all_passed and result['passed']
            parent.write_json(args.out / 'checkpoint_checks.json', checkpoints)
            print(json.dumps({'event': 'checkpoint_qualification', 'entry': name,
                              'seed': seed, 'passed': result['passed']}), flush=True)
        with torch.inference_mode():
            for context in p['contexts']:
                ids = parent.prompt(valid, seed, context, 64)
                records = qualify_context(models, ids, context, args.out, seed)
                contexts[f'{seed}-{context}'] = records
                all_passed = all_passed and all(r['passed'] for r in records.values())
            # Instrumentation and tensor diagnostics have finished before timing.
            for context in p['contexts']:
                ids = parent.prompt(valid, seed, context, p['decode_tokens'])
                x, following = ids[:, :context], ids[:, context:]
                for repetition in range(-p['warmups'], p['repetitions']):
                    names = list(p['entries']); order.shuffle(names)
                    for position, name in enumerate(names):
                        model = models[name]
                        (logits, state), full_ms = parent.timed(lambda: model(x, carry=True))
                        finite = bool(torch.isfinite(logits).all()); del logits
                        (logits, chunk_state), chunk_ms = parent.timed(lambda: parent.chunk_prefill(model, x, p['chunk_size']))
                        finite = finite and bool(torch.isfinite(logits).all()); del logits, chunk_state
                        decode_ms = []
                        for token in following.split(1, 1):
                            (logits, state), elapsed = parent.timed(lambda: model(token, state, carry=True))
                            finite = finite and bool(torch.isfinite(logits).all())
                            decode_ms.append(elapsed); del logits
                        del state
                        if repetition >= 0:
                            row = {'entry': name, 'seed': seed, 'context': context,
                                   'repetition': repetition, 'position_in_block': position,
                                   'full_prefill_ms': full_ms, 'chunk256_prefill_ms': chunk_ms,
                                   'decode_ms': decode_ms, 'input_sha256': sha_tensor(ids),
                                   'finite': finite, 'qualified': finite and contexts[f'{seed}-{context}'][name]['passed']
                                   and checkpoints[f'{name}-{seed}']['passed']}
                            with (args.out / 'timings.jsonl').open('a') as f:
                                f.write(json.dumps(row, allow_nan=False) + '\n')
                            rows += 1
                        all_passed = all_passed and finite
                    if repetition in [-1, p['repetitions'] - 1]:
                        print(json.dumps({'event': 'timing_block', 'seed': seed,
                                          'context': context, 'repetition': repetition,
                                          'elapsed_seconds': time.perf_counter() - started}), flush=True)
        del models, model
        gc.collect()
    parent.write_json(args.out / 'construction_ms.json', construction)
    code_unchanged = code_hashes == {path: parent.sha(HERE.parent.parent / path) for path in code_hashes}
    parent_unchanged = preserved == {path: parent.sha(HERE.parent.parent / path) for path in preserved}
    all_passed = all_passed and code_unchanged and parent_unchanged
    parent.write_json(args.out / 'completion.json', {
        'complete': all_passed, 'campaign_finished': True,
        'timing_rows': rows, 'expected_rows': len(p['entries'])*len(p['seeds'])*len(p['contexts'])*p['repetitions'],
        'measured_decode_calls': rows*p['decode_tokens'],
        'checkpoint_gates': len(checkpoints), 'context_gates': sum(map(len, contexts.values())),
        'elapsed_seconds': time.perf_counter() - started,
        'timing_sha256': parent.sha(args.out / 'timings.jsonl'),
        'code_unchanged_during_run': code_unchanged,
        'parent_files_unchanged': parent_unchanged})
    if not all_passed:
        raise SystemExit('Qualification failed; retained all raw diagnostic timings. No equivalent-inference claim.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.artifacts = args.artifacts.resolve(); args.out = args.out.resolve()
    run(args)
