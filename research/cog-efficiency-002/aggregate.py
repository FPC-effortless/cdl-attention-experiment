"""Recompute complete paired CPU results; reject missing or invalid evidence."""
from __future__ import annotations
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return {'n': len(a), 'median': float(np.median(a)),
            'p95': float(np.percentile(a, 95)),
            'min': float(a.min()), 'max': float(a.max())}


def paired(rows, p, context, numerator, denominator, metric, rng):
    ratios_by_seed = []
    for seed in p['seeds']:
        block = {}
        for row in rows:
            if row['context'] == context and row['seed'] == seed and row['entry'] in [numerator, denominator]:
                block[(row['entry'], row['repetition'])] = np.median(row['decode_ms']) if metric == 'decode_ms' else row[metric]
        ratios_by_seed.append(np.asarray([block[(numerator, rep)] / block[(denominator, rep)]
                                         for rep in range(p['repetitions'])]))
    samples = np.concatenate([a[rng.integers(0, len(a), size=(10000, len(a)))]
                              for a in ratios_by_seed], axis=1)
    boot = np.median(samples, axis=1)
    flat = np.concatenate(ratios_by_seed)
    return {'context': context, 'numerator': numerator, 'denominator': denominator,
            'metric': metric, 'paired_blocks': len(flat),
            'median_ratio': float(np.median(flat)),
            'bootstrap_95_low': float(np.percentile(boot, 2.5)),
            'bootstrap_95_high': float(np.percentile(boot, 97.5)),
            'per_seed_median_ratio': {str(s): float(np.median(a)) for s, a in zip(p['seeds'], ratios_by_seed)},
            'interval_scope': 'Descriptive paired-block bootstrap, resampled within each fixed training seed; not cross-hardware or population inference.'}


def aggregate(directory):
    p = json.loads((directory / 'protocol.json').read_text())
    done = json.loads((directory / 'completion.json').read_text())
    if not done['complete'] or not done['code_unchanged_during_run'] or not done['parent_files_unchanged']:
        raise ValueError('Campaign not fully qualified or source preservation failed')
    raw = (directory / 'timings.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest() != done['timing_sha256']:
        raise ValueError('Timing bytes changed since completion')
    rows = [json.loads(line) for line in raw.splitlines()]
    expected = set(itertools.product(p['entries'], p['seeds'], p['contexts'], range(p['repetitions'])))
    actual = [(r['entry'], r['seed'], r['context'], r['repetition']) for r in rows]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Missing, extra or duplicate timing cells')
    hashes = {}
    for r in rows:
        if not r['finite'] or not r['qualified'] or len(r['decode_ms']) != p['decode_tokens']:
            raise ValueError('Invalid or unqualified timing record')
        v = np.asarray([r['full_prefill_ms'], r['chunk256_prefill_ms'], *r['decode_ms']])
        if not np.isfinite(v).all() or not (v > 0).all():
            raise ValueError('Nonpositive or nonfinite timing')
        key = r['seed'], r['context'], r['repetition']
        hashes.setdefault(key, set()).add(r['input_sha256'])
    if any(len(values) != 1 for values in hashes.values()):
        raise ValueError('Mismatched paired input hashes')
    for seed, context, rep in itertools.product(p['seeds'], p['contexts'], range(p['repetitions'])):
        positions = [r['position_in_block'] for r in rows if (r['seed'], r['context'], r['repetition']) == (seed, context, rep)]
        if sorted(positions) != list(range(len(p['entries']))):
            raise ValueError('Invalid architecture-order permutation')
    checks = json.loads((directory / 'checkpoint_checks.json').read_text())
    expected_checkpoints = {f'{entry}-{seed}' for entry, seed in itertools.product(p['entries'], p['seeds'])}
    if set(checks) != expected_checkpoints or not all(c['passed'] for c in checks.values()):
        raise ValueError('Checkpoint gates incomplete or failed')
    contexts = {}
    for seed, context in itertools.product(p['seeds'], p['contexts']):
        records = json.loads((directory / 'context_checks' / f'{seed}-{context}.json').read_text())
        if set(records) != set(p['entries']) or not all(r['passed'] for r in records.values()):
            raise ValueError('Context gates incomplete or failed')
        for entry, record in records.items():
            contexts[entry, seed, context] = record
    if done['timing_rows'] != len(rows) or done['expected_rows'] != len(expected) \
            or done['measured_decode_calls'] != len(rows)*p['decode_tokens'] \
            or done['checkpoint_gates'] != len(checks) or done['context_gates'] != len(contexts):
        raise ValueError('Completion counters do not match recomputed evidence')
    summary, flat = {}, []
    for context, entry in itertools.product(p['contexts'], p['entries']):
        selected = [r for r in rows if r['entry'] == entry and r['context'] == context]
        q = {'full_prefill_ms': stats([r['full_prefill_ms'] for r in selected]),
             'chunk256_prefill_ms': stats([r['chunk256_prefill_ms'] for r in selected]),
             'decode_ms': stats([v for r in selected for v in r['decode_ms']]),
             'seed_decode_medians': {str(seed): float(np.median([v for r in selected if r['seed'] == seed for v in r['decode_ms']])) for seed in p['seeds']},
             'storage': contexts[entry, p['seeds'][0], context]['storage'],
             'prefill_state_file_bytes': contexts[entry, p['seeds'][0], context]['prefill_persistence']['state_file_bytes'],
             'postdecode_state_file_bytes': contexts[entry, p['seeds'][0], context]['persistence']['grouped_state_file_bytes']}
        if any(contexts[entry, seed, context]['storage'] != q['storage'] for seed in p['seeds']):
            raise ValueError('Unexplained seed-dependent state storage')
        summary[f'{entry}/{context}'] = q
        flat.append({'entry': entry, 'context': context,
                     'full_prefill_median_ms': q['full_prefill_ms']['median'],
                     'chunk256_prefill_median_ms': q['chunk256_prefill_ms']['median'],
                     'decode_median_ms': q['decode_ms']['median'], 'decode_p95_ms': q['decode_ms']['p95'],
                     'logical_state_bytes': q['storage']['after_prefill']['logical_bytes'],
                     'prefill_backing_bytes': q['storage']['after_prefill']['unique_storage_bytes'],
                     'one_decode_backing_bytes': q['storage']['after_one_decode']['unique_storage_bytes'],
                     'prefill_state_file_bytes': q['prefill_state_file_bytes']})
    rng = np.random.default_rng(20261206)
    comparisons = []
    pairs = [('liquid-original', 'liquid-' + variant) for variant in ['compact', 'recurrence', 'conv', 'combined']]
    pairs += [('liquid-original', 'gru-original'), ('liquid-combined', 'gru-original'),
              ('liquid-combined', 'gqa-original')]
    for context, (numerator, denominator), metric in itertools.product(p['contexts'], pairs, ['decode_ms', 'full_prefill_ms', 'chunk256_prefill_ms']):
        comparisons.append(paired(rows, p, context, numerator, denominator, metric, rng))
    write_json(directory / 'summary.json', {'cells': summary, 'paired_comparisons': comparisons,
                                           'validation': {'timing_rows': len(rows), 'decode_calls': len(rows)*p['decode_tokens'],
                                                          'checkpoint_gates': len(checks), 'context_gates': len(contexts),
                                                          'timing_sha256': done['timing_sha256']},
                                           'interval_warning': f"Repeated measurements on one host, {len(p['seeds'])} fixed trained seeds. Bootstrap intervals describe within-run timing variability only."})
    with (directory / 'summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=flat[0]); writer.writeheader(); writer.writerows(flat)
    worst_logits = max(v['comparisons']['decode_32_logits']['max_abs_error']
                       for v in contexts.values() if 'comparisons' in v)
    compact_exact = all(v['all_reference_values_exact'] for v in contexts.values() if v['entry'] == 'liquid-compact')
    greedy = sum(v.get('greedy_32_tokens_exact', False) for v in contexts.values())
    lines = ['# COG-EFFICIENCY-002 measured CPU results', '',
             f"Run kind: **{p['run_kind']}**. CPU FP32, B=1, two intra-op threads; original checkpoints; no retraining.", '',
             f"Verified {len(rows)} timed rows, {len(rows)*p['decode_tokens']:,} timed decode calls, {len(checks)} checkpoint gates and {len(contexts)} context gates.",
             f"Maximum optimized-versus-original 32-token continuation logit absolute error: **{worst_logits:.9g}** (unchanged tolerance 2e-4). Compaction-only exact: **{compact_exact}**. Exact 32-token greedy agreement: **{greedy} candidate/context cases**.", '',
             '## 1,024-token comparison', '',
             '| Entry | Full prefill ms | Chunk-256 prefill ms | Decode ms/token | Decode p95 ms | Prefill backing KiB | One-decode backing KiB |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for entry in p['entries']:
        if f'{entry}/1024' not in summary:
            continue
        q=summary[f'{entry}/1024']
        lines.append(f"| {entry} | {q['full_prefill_ms']['median']:.3f} | {q['chunk256_prefill_ms']['median']:.3f} | {q['decode_ms']['median']:.4f} | {q['decode_ms']['p95']:.4f} | {q['storage']['after_prefill']['unique_storage_bytes']/1024:.3f} | {q['storage']['after_one_decode']['unique_storage_bytes']/1024:.3f} |")
    lines += ['', '## Paired decode ratios', '',
              'Each row pairs the median of each 32-token decode trajectory within identical seed/context/repetition blocks. This differs from dividing the pooled medians above. The intervals resample blocks within fixed seeds; they do not establish portability.', '',
              '| Context | Numerator / denominator | Median ratio | Descriptive 95% interval |', '|---:|---|---:|---:|']
    for c in comparisons:
        if c['metric'] == 'decode_ms':
            lines.append(f"| {c['context']} | {c['numerator']} / {c['denominator']} | {c['median_ratio']:.3f} | {c['bootstrap_95_low']:.3f}–{c['bootstrap_95_high']:.3f} |")
    lines += ['', '## Scope', '',
              'The optimized COG arm is the Liquid-style hybrid (six convolutions, three COG memories, three sliding-attention layers). These timings do not characterize every COG architecture.', '',
              'Compaction and all per-call specialization costs are included. Preparation is reported separately in construction_ms.json. Storage figures count logical tensor leaves and deduplicated retained backing allocations using the original diagnostics. They are not process RSS, allocator reservation, peak working memory, or energy.', '',
              'GPU execution and energy consumption were not tested. No new task quality, training speed, larger-model, production-kernel, or long-context comprehension claim follows. Contexts over256 are outside the original training window.', '',
              'The original COG-EFFICIENCY-001 files remain byte-for-byte unchanged. This is a same-host fresh comparison and does not divide new timings by historical timings. All raw rows, hashes, gates and exploratory runs are retained.']
    (directory / 'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'validated': True, 'rows': len(rows), 'decode_calls':len(rows)*p['decode_tokens'],
                      'worst_decode_error': worst_logits, 'compact_exact': compact_exact,
                      'context1024': [row for row in flat if row['context']==1024]}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('directory', type=Path)
    aggregate(parser.parse_args().directory)
