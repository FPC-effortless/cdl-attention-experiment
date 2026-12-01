"""Validate completeness and publish separate quality, latency and memory results."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def quantile(values, q):
    values = sorted(values)
    x = (len(values) - 1) * q
    lo = int(x)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (x - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results', type=Path)
    a = ap.parse_args()
    root = a.results
    read = lambda name: json.loads((root / name).read_text())
    p = read('protocol.json')
    completion, checks, case_checks = read('completion.json'), read('checks.json'), read('case_checks.json')
    provenance, memory = read('provenance.json'), read('memory.json')
    rows = [json.loads(x) for x in (root / 'timings.jsonl').read_text().splitlines()]
    expected = {(arm, seed, context, rep) for arm in p['arms'] for seed in p['seeds']
                for context in p['contexts'] for rep in range(p['repetitions'])}
    observed = [(r['arm'], r['seed'], r['context'], r['repetition']) for r in rows]
    if len(observed) != len(set(observed)) or set(observed) != expected:
        raise ValueError('Missing, extra or duplicate timing rows; no complete report may be issued')
    expected_cells = {key[:3] for key in expected}
    memory_keys = [(r['arm'], r['seed'], r['context']) for r in memory]
    if len(memory_keys) != len(set(memory_keys)) or set(memory_keys) != expected_cells:
        raise ValueError('Missing, extra or duplicate memory cases')
    if not completion['complete'] or completion['timing_rows'] != len(expected):
        raise ValueError('Completion receipt mismatch')
    for row in rows:
        if len(row['decode_ms']) != p['decode_tokens']:
            raise ValueError('Incomplete decode trajectory')
    for seed in p['seeds']:
        for context in p['contexts']:
            digests = {r['input_sha256'] for r in rows if r['seed'] == seed and r['context'] == context}
            if len(digests) != 1:
                raise ValueError('Unmatched timed input tokens')
    quality = {}
    for arm in p['arms']:
        prov = [provenance[f'{arm}-{s}'] for s in p['seeds']]
        quality[arm] = {
            'mean_valid_nll': statistics.mean(r['final_valid_nll'] for r in prov),
            'seed_valid_nll': [r['final_valid_nll'] for r in prov],
            'mean_observed_train_seconds': statistics.mean(r['observed_train_seconds'] for r in prov),
            'params': [r['identity']['params'] for r in prov],
            'correctness_passed_seeds': [s for s in p['seeds'] if checks[f'{arm}-{s}']['passed']],
        }
    cells = []
    for context in p['contexts']:
        for arm in p['arms']:
            selected = [r for r in rows if r['arm'] == arm and r['context'] == context]
            mem = [r for r in memory if r['arm'] == arm and r['context'] == context]
            mem_ok = all(r.get('status') == 'complete' for r in mem)
            correct = all(checks[f'{arm}-{s}']['passed'] and case_checks[f'{arm}-{s}-{context}']['passed']
                          for s in p['seeds'])
            restore_ok = mem_ok and all(r['persistence']['passed'] for r in mem)
            full = [r['full_prefill_ms'] for r in selected]
            chunk = [r['chunk256_prefill_ms'] for r in selected]
            decode = [x for r in selected for x in r['decode_ms']]
            cell = {
                'arm': arm, 'context': context,
                'eligible_equivalent_inference': correct and restore_ok,
                'prefill_full_median_ms': statistics.median(full),
                'prefill_full_p95_ms': quantile(full, .95),
                'prefill_chunk256_median_ms': statistics.median(chunk),
                'prefill_chunk256_p95_ms': quantile(chunk, .95),
                'decode_token_median_ms': statistics.median(decode),
                'decode_token_p95_ms': quantile(decode, .95),
                'decode_trajectory_median_ms': statistics.median(sum(r['decode_ms']) for r in selected),
                'decode_tokens_per_second': p['decode_tokens'] * 1000 / statistics.median(sum(r['decode_ms']) for r in selected),
                'n_prefill_repetitions': len(selected), 'n_decode_tokens': len(decode),
                'memory_complete': mem_ok,
            }
            if mem_ok:
                for label in ['state_after_prefill', 'state_after_one_decode']:
                    for metric in ['logical_bytes', 'unique_storage_bytes']:
                        cell[f'{label}_{metric}'] = statistics.median(r[label][metric] for r in mem)
                for metric in ['process_lifetime_peak_rss_bytes', 'process_peak_rss_before_inference_bytes', 'model_load_page_cache_ms']:
                    cell[metric] = statistics.median(r[metric] for r in mem)
                for metric in ['state_file_bytes', 'save_fsync_ms', 'page_cache_load_ms']:
                    cell[f'persistence_{metric}'] = statistics.median(r['persistence'][metric] for r in mem)
            paired = []
            for seed in p['seeds']:
                for rep in range(p['repetitions']):
                    own = next(r for r in selected if r['seed'] == seed and r['repetition'] == rep)
                    gru = next(r for r in rows if r['arm'] == 'gru' and r['seed'] == seed and r['context'] == context and r['repetition'] == rep)
                    paired.append({'seed': seed, 'repetition': rep,
                                   'full_prefill_ratio_vs_gru': own['full_prefill_ms'] / gru['full_prefill_ms'],
                                   'decode_trajectory_ratio_vs_gru': sum(own['decode_ms']) / sum(gru['decode_ms'])})
            cell['paired_ratios_vs_gru'] = paired
            cells.append(cell)
    report = {'study': p['study'], 'protocol': p, 'environment': read('environment.json'),
              'complete': True, 'quality': quality, 'cells': cells,
              'passed_checkpoints': sum(c['passed'] for c in checks.values()),
              'total_checkpoints': len(checks), 'completion': completion,
              'limitations': [
                  'CPU eager reference implementation at Nano scale; no GPU, quantized or production-kernel inference claim.',
                  'Original English TinyStories validation quality; no Nigerian language, retrieval or reasoning qualification.',
                  'Contexts above training horizon measure systems extrapolation only.',
                  'Empirical p95 uses correlated repeated measurements; it is not a confidence interval.',
                  'Energy unmeasured. Runtime cannot substitute for joules.',
                  'Training seconds are observational across hosted runners.',
                  'Persistence is a session-state round trip and cached filesystem I/O, not a cold reboot or power-loss test.',
              ]}
    (root / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    fields = sorted({k for r in cells for k in r if k != 'paired_ratios_vs_gru'})
    with (root / 'summary.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: v for k, v in r.items() if k in fields} for r in cells)
    lines = ['# COG-EFFICIENCY-001: measured reference CPU inference', '',
             f"Correctness gates passed: {report['passed_checkpoints']}/{report['total_checkpoints']} trained checkpoints.",
             '', '## Training evidence', '',
             '| Arm | Mean held-out NLL | Observed train seconds | Correctness seeds |',
             '|---|---:|---:|---|']
    for arm, q in quality.items():
        lines.append(f"| {arm} | {q['mean_valid_nll']:.6f} | {q['mean_observed_train_seconds']:.1f} | {q['correctness_passed_seeds']} |")
    lines += ['', 'Training durations came from different hosted runners and are not controlled timing.', '', '## Inference', '',
              'Medians over all three seeds and ten measured repetitions per seed; B=1, CPU FP32, two PyTorch threads. Both prefills use the unchanged API, including full vocabulary projection at every input position.', '']
    for context in p['contexts']:
        lines += [f'### {context} input tokens', '',
                  '| Arm | Equivalent inference qualified | Full prefill ms | Chunk-256 prefill ms | Decode ms/token | Decode p95 ms | State logical KiB | State backing KiB | Fresh process peak MiB |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in [x for x in cells if x['context'] == context]:
            val = lambda key, div: f'{r[key]/div:.2f}' if key in r else 'missing'
            lines.append(f"| {r['arm']} | {r['eligible_equivalent_inference']} | {r['prefill_full_median_ms']:.3f} | {r['prefill_chunk256_median_ms']:.3f} | {r['decode_token_median_ms']:.3f} | {r['decode_token_p95_ms']:.3f} | {val('state_after_prefill_logical_bytes',1024)} | {val('state_after_prefill_unique_storage_bytes',1024)} | {val('process_lifetime_peak_rss_bytes',1048576)} |")
        lines += ['']
    lines += ['## Limits', ''] + ['- ' + x for x in report['limitations']]
    lines += ['', 'State backing storage is not process memory. Fresh-process lifetime peak includes interpreter, checkpoint/model loading, inference and persistence. See memory.json for before/after-decode state and individual seed values.', '',
              'No universal architecture winner is selected. Timings for an unqualified equivalent-inference row remain diagnostic only.', '']
    (root / 'RESULTS.md').write_text('\n'.join(lines))
    print(json.dumps({'complete': True, 'checkpoints': len(checks), 'passed': report['passed_checkpoints'], 'cells': len(cells)}))


if __name__ == '__main__':
    main()
