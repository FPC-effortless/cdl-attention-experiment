"""Compare new computed outputs with explicitly transcribed prior summaries.

This script is an adjudicator only. Neither selectors nor data admission read
the prior-result transcription, so it cannot influence their predictions.
Matching summaries is not recovery of the lost implementation or commit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=HERE / 'evidence')
    args = parser.parse_args()
    paths = {'prior': HERE / 'prior_reported_results.json',
             'selector': args.evidence / 'selector_results.json',
             'adjudication': args.evidence / 'adjudication.json',
             'continuation': args.evidence / 'continuation_results.json'}
    raw = {name: path.read_bytes() for name, path in paths.items()}
    prior, selector, adjudication, continuation = (json.loads(raw[k]) for k in paths)
    tolerance = prior['comparison_absolute_tolerance']
    if tolerance != 1e-10 or prior['not_an_original_machine_receipt'] is not True:
        raise ValueError('prior comparison contract changed')
    checks = []

    def compare(name, actual, expected):
        if type(actual) not in (int, float) or not math.isfinite(actual):
            raise ValueError(f'nonfinite comparison outcome: {name}')
        difference = abs(actual - expected)
        checks.append({'name': name, 'recomputed': actual, 'previously_reported': expected,
                       'absolute_difference': difference, 'passes': difference <= tolerance})

    for metric, methods in prior['selection_mean_regret'].items():
        for method, expected in methods.items():
            compare(f'selection/{metric}/{method}', selector['metrics'][metric]['summary'][method]['mean_regret'], expected)
    for seed, methods in prior['language_seed_sensitivity'].items():
        for method, expected in methods.items():
            compare(f'seed_sensitivity/language_bpb/{seed}/{method}',
                    adjudication['seed_sensitivity']['metrics']['language_bpb']['seedwise_mean_regret'][seed][method], expected)
    for metric, expected in prior['constant_targets'].items():
        if selector['metrics'][metric]['status'] != 'constant_target_no_discrimination':
            raise ValueError(f'constant target changed: {metric}')
        compare(f'constant/{metric}', selector['metrics'][metric]['constant_value'], expected)
    for actual_name, prior_name in [('primary_configurations', 'primary_configurations'),
                                   ('primary_passing', 'primary_joint_passes'),
                                   ('all_random_full_configurations', 'random_full_configurations'),
                                   ('all_random_full_passing', 'random_full_joint_passes')]:
        compare(f'qualification/{actual_name}', adjudication['joint_gate'][actual_name], prior[prior_name])
    for row in continuation['descriptive_summaries']:
        prefix, k = row['prefix_seconds'], row['shortlist_size']
        for key, previous in [('paired_seed_count', 'paired_seeds'), ('mean_shortlist_regret_bpb', 'mean_regret'),
                              ('seeds_retaining_an_endpoint_winner', 'winner_retained_seeds')]:
            compare(f'continuation/{prefix}/{k}/{key}', row[key], prior['continuation'][previous])
        compare(f'continuation/{prefix}/{k}/random_regret', row['mean_exact_random_regret_bpb'],
                prior['continuation'][f'exact_random_regret_k{k}'])
    costs = continuation['archived_full_panel_accounting']
    compare('archived_cost/training_seconds', costs['training_seconds'], prior['continuation']['archived_training_seconds'])
    compare('archived_cost/evaluation_seconds', costs['phase_seconds']['evaluation_seconds'], prior['continuation']['archived_evaluation_seconds'])
    compare('archived_cost/local_fit_wall_seconds', costs['local_fit_wall_seconds'], prior['continuation']['archived_local_fit_wall_seconds'])
    result = {'basis': 'Comparison against a conversation transcription, not a recovered original output file.',
              'lost_commit_recovered': False, 'original_implementation_byte_identity_claimed': False,
              'policy_tuned_to_match_reference': False, 'absolute_tolerance': tolerance,
              'compared_scalar_count': len(checks), 'all_pass': all(c['passes'] for c in checks),
              'maximum_absolute_difference': max(c['absolute_difference'] for c in checks),
              'input_sha256': {name: hashlib.sha256(value).hexdigest() for name, value in raw.items()},
              'checks': checks}
    out = args.evidence / 'reconstruction_comparison.json'
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: result[k] for k in ('compared_scalar_count', 'all_pass', 'maximum_absolute_difference')}))
    if not result['all_pass']:
        raise SystemExit('Reconstruction discrepancy: inspect the recorded checks before publication.')


if __name__ == '__main__':
    main()
