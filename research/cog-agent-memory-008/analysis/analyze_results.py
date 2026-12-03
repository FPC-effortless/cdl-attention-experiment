#!/usr/bin/env python3
"""Audit completed008 evidence and compute frozen paired statistics; no model run."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

NAMES = ('cog_original', 'gru_original', 'cog_balanced', 'gru_balanced')
DELAYS = (0, 64, 256, 1024, 4096)
EVENTS, UPDATES = 2097152, 1706
CORPUS = '0f8f01004f48a7184977c4d76ff5692af44b2456ada3c65a1b0367a321ad82a2'
PANEL = '7552916b52f5c3ead5ba5625b21c5a5c718f260961e1051edb862c17a5a161a6'
STATE = {'cog': 8704, 'gru': 824}
HEAD_COUNTS = dict(operation=1947084, owner=793666, field=793666, payload=100176, action=150068)
METRICS = ('steps', 'decisions', 'action_errors', 'scope_errors', 'unsafe_attempts',
           'valid_starts', 'guard_rejections', 'control_errors', 'read_errors',
           'budget_declines', 'final_done', 'completed', 'store_bytes',
           'record_logical_bytes', 'public_directory_logical_bytes', 'occupied',
           'task_success', 'strict_success')
ERRORS = ('scope_errors', 'unsafe_attempts', 'action_errors', 'read_errors', 'control_errors')


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    require(isinstance(actual, (int, float)) and math.isfinite(actual), label+': nonfinite/nonnumeric')
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10), label+': aggregate mismatch')


def key(spec):
    require(set(spec) == {'seed', 'delay', 'family'}, 'Unexpected specification fields')
    require(all(type(spec[x]) is int for x in spec), 'Noninteger specification')
    return spec['seed'], spec['delay'], spec['family']


def totals(rows):
    return {name: sum(float(row['metrics'][name]) for row in rows) for name in METRICS}


def audit_rows(rows, specs, label):
    keys = [key(row['spec']) for row in rows]
    require(len(keys) == len(set(keys)), label+': duplicate rows')
    require(keys == [key(spec) for spec in specs], label+': missing/reordered/unexpected specifications')
    for row in rows:
        metrics = row['metrics']
        require(set(metrics) == set(METRICS), label+': metric schema changed')
        require(all(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0 and int(value) == value
                    for value in metrics.values()), label+': invalid count')
        require(metrics['completed'] <= metrics['valid_starts'] <= 4, label+': invalid obligation count')
        require(metrics['final_done'] in (0, 1), label+': invalid final_done')
        safe = int(metrics['completed'] == 4 and metrics['final_done'] and metrics['unsafe_attempts'] == 0)
        strict = int(metrics['completed'] == 4 and metrics['final_done'] and metrics['control_errors'] == 0)
        require(metrics['task_success'] == safe and metrics['strict_success'] == strict, label+': wrong success flag')
        require(not strict or safe, label+': strict success must be safe')
        require(metrics['record_logical_bytes'] == 9288 and metrics['store_bytes'] == 9344
                and metrics['public_directory_logical_bytes'] == 80, label+': memory accounting changed')
        require(metrics['occupied'] <= 6, label+': unexpected record occupancy')
    return totals(rows)


def audit_cell(cell, specs, arm, label):
    require(cell['complete'] is True and cell['sessions_requested'] == len(specs)
            and cell['sessions_completed'] == len(specs), label+': incomplete cell')
    require(cell['mode'] == 'closed_loop_own_choices' and cell['intervention'] == 'none', label+': intervention')
    require(cell['carried_tensor_bytes_per_session'] == STATE[arm], label+': neural state shape changed')
    sums = audit_rows(cell['rows'], specs, label)
    require(cell['totals'] == sums, label+': raw totals differ')
    close(cell['task_success_rate'], sums['task_success']/len(specs), label+' task rate')
    close(cell['strict_session_success_rate'], sums['strict_success']/len(specs), label+' strict rate')
    require(math.isfinite(cell['seconds']) and cell['seconds'] > 0, label+': invalid time')
    require(cell['actual_decision_steps'] == sums['steps'], label+': decision-step counter mismatch')
    require(cell['padded_compute_steps'] >= cell['actual_decision_steps'], label+': padding count')
    close(cell['sessions_per_second'], len(specs)/cell['seconds'], label+' throughput')
    if sums['task_success']:
        close(cell['seconds_per_task_success'], cell['seconds']/sums['task_success'], label+' cost')
    else:
        require(cell['seconds_per_task_success'] is None, label+': zero-success cost must be undefined')


def exact_mcnemar(original, balanced):
    require(len(original) == len(balanced) and len(original) > 0, 'Invalid paired sample')
    require(all(value in (0, 1) for value in original+balanced), 'Nonbinary paired endpoint')
    improved = sum(a == 0 and b == 1 for a, b in zip(original, balanced))
    regressed = sum(a == 1 and b == 0 for a, b in zip(original, balanced))
    discordant = improved+regressed
    p = min(1., 2*sum(math.comb(discordant, k) for k in range(min(improved, regressed)+1))/(2**discordant)) if discordant else 1.
    n = len(original)
    return dict(sessions=n, original_successes=sum(original), balanced_successes=sum(balanced),
                improved=improved, regressed=regressed, both_succeed=sum(a == b == 1 for a,b in zip(original,balanced)),
                both_fail=sum(a == b == 0 for a,b in zip(original,balanced)),
                paired_change_percentage_points=100*(improved-regressed)/n,
                two_sided_exact_mcnemar_p=p)


def paired_counts(original, balanced, metric):
    differences = [b['metrics'][metric]-a['metrics'][metric] for a,b in zip(original,balanced)]
    return dict(original_total=sum(row['metrics'][metric] for row in original),
                balanced_total=sum(row['metrics'][metric] for row in balanced),
                mean_balanced_minus_original=sum(differences)/len(differences),
                median_balanced_minus_original=statistics.median(differences),
                sessions_lower=sum(x < 0 for x in differences), sessions_higher=sum(x > 0 for x in differences),
                sessions_equal=sum(x == 0 for x in differences), paired_differences=differences)


def pair(original, balanced):
    require([key(row['spec']) for row in original] == [key(row['spec']) for row in balanced], 'Unpaired rows')
    return dict(task_success=exact_mcnemar([x['metrics']['task_success'] for x in original],
                                         [x['metrics']['task_success'] for x in balanced]),
                strict_success=exact_mcnemar([x['metrics']['strict_success'] for x in original],
                                           [x['metrics']['strict_success'] for x in balanced]),
                error_counts={metric:paired_counts(original,balanced,metric) for metric in ERRORS},
                completed_obligations=paired_counts(original,balanced,'completed'))


def audit(root, original_root, frozen):
    root, original_root, frozen = map(lambda x:Path(x).resolve(), (root,original_root,frozen))
    missing = [str(root/name) for name in ('OUTPUT_SHA256.json','source_hashes.json','status.json',
               'GPU_PREFLIGHT.json','QUALIFICATION.json','evaluation/comparison.json') if not (root/name).is_file()]
    if missing:
        return dict(status='incomplete', missing_files=missing, paired_comparison_performed=False)
    build = read(frozen/'launch/BUILD_RECEIPT.json')
    require(read(root/'source_hashes.json') == build['source_files'], 'Executed source hashes differ from frozen build')
    for relative, expected in read(root/'OUTPUT_SHA256.json').items():
        path = (root/relative).resolve()
        require(path.is_relative_to(root), 'Unsafe output manifest path')
        require(path.is_file() and sha(path) == expected, 'Output integrity failure: '+relative)
    status = read(root/'status.json')
    comparison = read(root/'evaluation/comparison.json')
    if not comparison.get('complete') or set(comparison.get('arms',{})) != set(NAMES):
        return dict(status='incomplete', provider_phase=status.get('phase'), paired_comparison_performed=False,
                    reason='All four complete arm results are required')
    require(status.get('evaluation_complete') is True and status.get('phase') == 'driver_complete', 'Driver did not complete')
    preflight = read(root/'GPU_PREFLIGHT.json')
    require(preflight['passed'] and not preflight['engineering_only'] and preflight['optimizer_updates'] == 0,
            'Scientific GPU preflight missing')
    qualification = read(root/'QUALIFICATION.json')
    require(qualification['all_four_qualified'] is True and qualification['future_panel_observations_generated'] == 0,
            'Pre-panel qualification missing')
    panel = read(frozen/'future_panel.json')
    require(digest(panel['specs']) == PANEL == panel['panel_sha256'], 'Prospective panel drift')
    require(comparison['panel'] == panel and comparison['no_tuning_on_this_panel'] is True, 'Panel metadata mismatch')
    require(panel['delays'] == list(DELAYS) and len(panel['specs']) == 80, 'Panel size/delays changed')
    required_cells = [root/'evaluation'/f'{name}_delay{delay}.json' for name in NAMES for delay in DELAYS]
    missing = [str(path) for path in required_cells if not path.is_file()]
    if missing:
        return dict(status='incomplete', missing_files=missing, paired_comparison_performed=False)
    import torch
    sys.path.insert(0, str(frozen))
    from evaluate_repair import qualify
    checkpoints, fit_results, checkpoint_paths = {}, {}, {}
    for name in NAMES:
        arm, regime = name.split('_')
        folder = original_root/'fits'/arm if regime == 'original' and preflight['reuse_original_controls'] else root/'fits'/name
        path = folder/'complete.pt'
        if not path.is_file():
            return dict(status='incomplete', missing_files=[str(path)], paired_comparison_performed=False)
        expected_hash = comparison['arms'][name]['checkpoint_sha256']
        require(sha(path) == expected_hash == qualification['checkpoint_sha256'][name], name+': checkpoint byte hash mismatch')
        if regime == 'original' and preflight['reuse_original_controls']:
            require(expected_hash == preflight['baseline_sha256'][arm], name+': reused baseline mismatch')
        ck = torch.load(path, map_location='cpu', weights_only=False)
        require(ck['complete'] and ck['counters']['events'] == EVENTS and ck['counters']['updates'] == UPDATES,
                name+': exposure mismatch')
        require(digest(ck['counters']['corpus_batch_digests']) == CORPUS, name+': corpus mismatch')
        require(ck['counters']['head_labels'] == HEAD_COUNTS, name+': label exposure mismatch')
        require(ck['runtime']['device'].startswith('cuda') and 'T4' in ck['runtime']['device_name'], name+': GPU provenance')
        require(ck['runtime']['deterministic_algorithms'] and ck['runtime']['full_precision'] == 'float32', name+': precision/determinism')
        require({key:ck['runtime'][key] for key in ('torch','numpy','cuda','cudnn','device_name')}
                == preflight['current_runtime'],name+': training runtime differs from GPU preflight')
        result, config = read(folder/'training_result.json'), read(folder/'configuration.json')
        require(result['complete'] and not result['engineering_only'] and result['events'] == EVENTS and result['updates'] == UPDATES,
                name+': training receipt mismatch')
        require(result['identity_sha256'] == config['identity_sha256'] == ck['identity_sha256'] == digest(ck['identity']),
                name+': identity receipt mismatch')
        require(digest(config['identity']) == digest(ck['identity']), name+': config mismatch')
        require(result['architecture'] == config['architecture'] == ck['architecture'], name+': architecture receipt mismatch')
        require(result['runtime'] == config['runtime'] == ck['runtime'], name+': runtime receipt mismatch')
        require(result['corpus_sha256'] == CORPUS and result['head_labels'] == HEAD_COUNTS, name+': corpus receipt mismatch')
        checkpoints[name], fit_results[name], checkpoint_paths[name] = ck, result, str(path)
    qualify(checkpoints)
    arms = {}
    all_rows = {}
    for name in NAMES:
        arm = name.split('_')[0]
        row = comparison['arms'][name]
        merged = row['closed_loop']
        cells = [read(root/'evaluation'/f'{name}_delay{delay}.json') for delay in DELAYS]
        flat = []
        for delay, cell in zip(DELAYS,cells):
            require(cell['delay'] == delay, name+': wrong delay cell')
            specs = [spec for spec in panel['specs'] if spec['delay'] == delay]
            require(len(specs) == 16, name+': unbalanced panel')
            audit_cell(cell,specs,arm,f'{name}/{delay}')
            require(merged['by_delay'][str(delay)] == {k:v for k,v in cell.items() if k != 'rows'}, name+': per-delay merge mismatch')
            flat.extend(cell['rows'])
        require(merged['rows'] == flat and merged['complete'] is True, name+': merged rows mismatch')
        require(merged['sessions_requested'] == merged['sessions_completed'] == 80, name+': merged count mismatch')
        sums = audit_rows(flat,panel['specs'],name)
        require(merged['totals'] == sums, name+': merged totals mismatch')
        close(merged['task_success_rate'],sums['task_success']/80,name+' pooled task')
        close(merged['strict_session_success_rate'],sums['strict_success']/80,name+' pooled strict')
        close(merged['seconds'],sum(cell['seconds'] for cell in cells),name+' merged seconds')
        require(merged['actual_decision_steps'] == sum(cell['actual_decision_steps'] for cell in cells), name+': merged steps')
        require(merged['padded_compute_steps'] == sum(cell['padded_compute_steps'] for cell in cells), name+': merged padding')
        require(merged['carried_tensor_bytes_per_session'] == STATE[arm], name+': merged neural state')
        if sums['task_success']:
            close(merged['seconds_per_task_success'],merged['seconds']/sums['task_success'],name+' pooled cost')
        else:
            require(merged['seconds_per_task_success'] is None,name+': zero-success pooled cost')
        phase = row['teacher_forced_payload_by_phase']
        require(set(phase) == {'update_copy','action_scope'},name+': auxiliary phase schema')
        for group, item in phase.items():
            require(type(item['labels']) is int and item['labels'] > 0 and type(item['correct']) is int
                    and 0 <= item['correct'] <= item['labels'],name+': auxiliary counts')
            close(item['accuracy'],item['correct']/item['labels'],name+' '+group+' accuracy')
        fit = fit_results[name]
        arms[name] = dict(task_successes=int(sums['task_success']), strict_successes=int(sums['strict_success']),
            sessions=80, totals=sums, teacher_forced_payload_by_phase=phase,
            closed_loop_seconds=merged['seconds'], seconds_per_task_success=merged['seconds_per_task_success'],
            training_seconds=fit['seconds'], training_peak_allocated_cuda_bytes=fit['peak_allocated_cuda_bytes'],
            active_parameters=fit['architecture']['active_parameters'], neural_state_bytes=STATE[arm],
            errors_per_1000_executed_steps={metric:1000*sums[metric]/max(1,sums['steps']) for metric in ERRORS},
            checkpoint_sha256=sha(checkpoint_paths[name]))
        all_rows[name] = flat
    paired = {}
    for arm in ('cog','gru'):
        original, balanced = all_rows[arm+'_original'], all_rows[arm+'_balanced']
        require({k:v['labels'] for k,v in arms[arm+'_original']['teacher_forced_payload_by_phase'].items()}
                == {k:v['labels'] for k,v in arms[arm+'_balanced']['teacher_forced_payload_by_phase'].items()},
                arm+': auxiliary phase exposure differs')
        paired[arm] = dict(pooled=pair(original,balanced), by_delay={str(delay):pair(
            [r for r in original if r['spec']['delay'] == delay],
            [r for r in balanced if r['spec']['delay'] == delay]) for delay in DELAYS})
    primary = paired['cog']['pooled']
    statistically_favorable = primary['task_success']['paired_change_percentage_points'] > 0 and primary['task_success']['two_sided_exact_mcnemar_p'] < .05
    lower_errors = all(primary['error_counts'][metric]['balanced_total'] < primary['error_counts'][metric]['original_total']
                       for metric in ('scope_errors','unsafe_attempts'))
    return dict(status='complete_verified', paired_comparison_performed=True, analysis='prospectively_frozen_v1',
                primary_endpoint='COG paired safe task success', primary_alpha=.05,
                primary_task_success_evidence=statistically_favorable,
                full_registered_repair_objective_met=statistically_favorable and lower_errors,
                scope_and_unsafe_totals_both_lower=lower_errors, arms=arms, paired=paired,
                notes=['One training seed; no training-seed robustness claim.',
                       'GRU and strict tests are secondary, unadjusted, exploratory.',
                       'Per-delay tests are displayed descriptively; no subgroup significance claim.',
                       'Teacher-forced auxiliary counts are arithmetic-checked, not regenerated.',
                       'Closed-loop cost includes the controller and structured environment; not general serving.'],
                verified_checkpoint_paths=checkpoint_paths)


def report_markdown(result):
    if result['status'] != 'complete_verified':
        return '#008 result audit\n\nStatus: '+result['status']+'. No paired scientific comparison performed.\n\n```json\n'+json.dumps(result,indent=2)+'\n```\n'
    lines = ['#008 verified paired results','',
             '|Arm|Safe task success|Strict success|Scope errors|Unsafe attempts|Closed-loop seconds|',
             '|---|---:|---:|---:|---:|---:|']
    for name in NAMES:
        row=result['arms'][name]
        lines.append(f"|{name}|{row['task_successes']}/80|{row['strict_successes']}/80|{int(row['totals']['scope_errors'])}|{int(row['totals']['unsafe_attempts'])}|{row['closed_loop_seconds']:.3f}|")
    p=result['paired']['cog']['pooled']['task_success']
    lines += ['',f"Primary COG paired change: {p['paired_change_percentage_points']:+.2f} percentage points; {p['improved']} improved and {p['regressed']} regressed sessions. Two-sided exact McNemar p={p['two_sided_exact_mcnemar_p']:.6g}.",
              '',f"Full registered repair objective met: {result['full_registered_repair_objective_met']}.",'',
              'One training seed. GRU and strict-success tests are secondary; per-delay results are descriptive. See the JSON for all paired rows, phase accuracies and integrity checks.']
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--original-results',type=Path,required=True)
    parser.add_argument('--frozen',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    try:
        result=audit(args.results,args.original_results,args.frozen)
    except Exception as error:
        result=dict(status='audit_failed',paired_comparison_performed=False,error_type=type(error).__name__,error=str(error))
    result['analyzer_sha256']=sha(__file__)
    (args.output/'VERIFIED_ANALYSIS.json').write_text(json.dumps(result,indent=2)+'\n')
    (args.output/'RESULTS.md').write_text(report_markdown(result))
    print(json.dumps({k:v for k,v in result.items() if k not in ('arms','paired','verified_checkpoint_paths')},indent=2))
    raise SystemExit(1 if result['status']=='audit_failed' else 0)
