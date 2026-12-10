"""Reproduce the offline audit. This program cannot launch model training."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

from cogselect.accounting import bill_template, complete_bill, historical_ledger, scaling_scenarios
from cogselect.continuation import run_continuation
from cogselect.evidence import ROOT, SOURCE, load_walsh, normalized_path, verify_sources
from cogselect.static import run_static
from cogselect.stress import run_stress


def safe_destination(out: Path) -> Path:
    out = out.resolve()
    if out == ROOT or ROOT.is_relative_to(out) or out.is_relative_to(SOURCE.resolve()):
        raise ValueError("Output must be a fresh directory outside historical sources")
    if out.exists():
        raise FileExistsError("Refusing to overwrite existing output; choose a fresh directory")
    return out


def write_json(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def write_csv(path, records):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run(out: Path) -> dict:
    out = safe_destination(out)
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    source_verification = verify_sources()
    data, _ = load_walsh()
    static = run_static(normalized_path())
    continuation = run_continuation(data)
    stress = run_stress()
    ledger = historical_ledger(data)
    scaling = scaling_scenarios()
    after = verify_sources()
    if after != source_verification:
        raise RuntimeError("Historical evidence changed during analysis")
    out.mkdir(parents=True, exist_ok=False)
    records = {
        'static_results.json': static,
        'continuation_results.json': continuation,
        'synthetic_stress_results.json': stress,
        'historical_resource_ledger.json': ledger,
        'scaling_scenarios.json': scaling,
        'source_verification.json': {'files': source_verification, 'verified_before_and_after': True,
                                    'model_weights_loaded': False, 'new_training_executed': False},
        'prospective_cost_template.json': {'items': bill_template(), 'current_bill': complete_bill(bill_template()),
                                          'training_authorized_by_this_file': False},
    }
    for name, value in records.items():
        write_json(out / name, value)
    flat_static = []
    for policy, row in static['language_frozen_shortlists']['summary'].items():
        flat_static.append({'policy': policy, 'retained_configurations': row['shortlist_size'],
                            **{m + '_coverage_regret': row['metrics'][m]['best_available_regret']
                               for m in ('language_bpb', 'eight_long', 'reset')},
                            **{m + '_language_finalist_regret': row['metrics'][m]['language_finalist_regret']
                               for m in ('eight_long', 'reset')}})
    write_csv(out / 'static_summary.csv', flat_static)
    write_csv(out / 'continuation_summary.csv', [
        {'policy': r['policy'], 'mean_finalists': r['mean_finalists'],
         'language_regret_bpb': r['mean_language_regret_bpb'],
         'winner_retention': r['probability_retaining_endpoint_winner'],
         'native_retention': r['probability_retaining_native'],
         'nominal_training_seconds': r['mean_resources']['nominal_training_seconds'],
         'recorded_training_seconds': r['mean_resources']['recorded_prefix_training_seconds_sum'],
         'nominal_reduction_fraction': r['nominal_training_fraction_reduction'],
         'local_analogue_lower_seconds': r['mean_local_analogue_seconds_interval'][0],
         'local_analogue_upper_seconds': r['mean_local_analogue_seconds_interval'][1],
         'complete_cost_or_actual_savings_measured': False} for r in continuation['summaries']])
    write_csv(out / 'scaling_scenarios.csv', scaling['rows'])
    evidence_files = sorted(p for p in out.iterdir() if p.is_file())
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence_files}
    write_json(out / 'scientific_output_hashes.json', hashes)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    measurement = {
        'activity': 'Local offline analysis and evidence serialization only',
        'wall_seconds': time.perf_counter() - start_wall,
        'process_cpu_seconds': time.process_time() - start_cpu,
        'process_peak_rss_kib_linux': usage.ru_maxrss,
        'python': platform.python_version(), 'numpy': np.__version__,
        'platform': platform.platform(), 'process_cpu_count_available': os.cpu_count(),
        'gpu_training_launched': False, 'model_weights_loaded': False,
        'measurement_scope_exclusions': ['agent reasoning and tool calls', 'source recovery', 'test suite',
            'plotting', 'packaging and upload', 'development labor'],
        'energy_joules': None, 'billed_compute_cost_usd': None,
        'scientific_outputs_exclude_nondeterministic_execution_timing': True,
    }
    write_json(out / 'execution_receipt.json', measurement)
    return {'output': str(out), 'scientific_files': len(hashes), 'wall_seconds': measurement['wall_seconds'],
            'process_cpu_seconds': measurement['process_cpu_seconds'],
            'source_files_verified': len(source_verification), 'new_training_executed': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='Fresh directory; existing output is never overwritten')
    args = parser.parse_args()
    print(json.dumps(run(args.out), indent=2))
