"""Bounded fresh native/capture admission for forward-only affine compilation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

POLICY = 'affine_forward_no_contraction_eager_backward'
CORPUS = '002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca'
ARMS = (('native', 0.), ('anisotropic', 0.), ('anisotropic', .2), ('rotation', 0.), ('rotation', .2))


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def native_admissible(candidate):
    flags = ('native_two_update_parity', 'eager_exact_repeatability', 'identical_gradient_replay_exact')
    steps = candidate.get('steps', {})
    identities = candidate.get('execution_policy', {}).get('boundary', {}).get('identity_checks', {})
    return (candidate.get('status') == 'diagnostic_complete'
            and candidate.get('config', {}).get('compiler_mode') == POLICY
            and candidate.get('execution_environment', {}).get('deterministic_algorithms') is True
            and candidate.get('initial_alignment', {}).get('pass') is True
            and bool(identities) and all(value is True for value in identities.values())
            and all(candidate.get(key) is True for key in flags)
            and set(steps) == {'1', '2'}
            and all(row.get('instrumentation_eager', {}).get('pass') is True
                    and row.get('instrumentation_compiled', {}).get('pass') is True
                    for row in steps.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-jsonl', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--wall-seconds', type=int, default=1200)
    parser.add_argument('--secondary-blackwell', action='store_true', required=True)
    args = parser.parse_args()
    if not 1 <= args.wall_seconds <= 1200:
        parser.error('Wall cap must be 1..1200 seconds')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir.resolve()
    started = time.monotonic()
    worker_script = Path(__file__).with_name('forward_only_worker.py').resolve()
    receipt = {
        'schema_version': 1, 'status': 'diagnostic_failed', 'policy': POLICY,
        'scope': 'fresh native isolation, two exact real-capture replays, conditional unchanged five-arm gate',
        'hardware_scope': 'secondary_blackwell', 'original_t4_reproduction': False,
        'qualification_passed': False, 'secondary_blackwell_five_arm_qualification_passed': False,
        'full_training_started': False, 'wall_seconds': args.wall_seconds,
        'deterministic_algorithms': True, 'deterministic_warn_only': False,
        'candidate_native_admissible': False, 'candidate_capture_admissible': False,
        'candidate_selected': None, 'workers': {},
        'qualification_arms': [{'arm': arm, 'gain': gain} for arm, gain in ARMS],
        'campaign_source_sha256': sha(Path(__file__)), 'worker_source_sha256': sha(worker_script),
        'policy_source_sha256': sha(Path(__file__).with_name('forward_only_policy.py')),
        'architecture_derivative_optimizer_data_tolerances_changed': False,
    }
    environment = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')

    def save():
        receipt['elapsed_seconds'] = time.monotonic() - started
        (output / 'CAMPAIGN.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')

    def worker(label, kind, arm='native', gain=0., capture=None, local_cap=None):
        remaining = args.wall_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError('Campaign wall cap exhausted')
        report, log = output / (label + '.json'), output / (label + '.log')
        command = [sys.executable, str(worker_script), '--kind', kind, '--output', str(report)]
        if kind in ('native', 'qualification'):
            command += ['--validation-jsonl', str(args.validation_jsonl.resolve())]
        if kind == 'qualification':
            command += ['--arm', arm, '--gain', str(gain)]
        if kind == 'replay':
            command += ['--scan-capture', str(capture)]
        row = {'kind': kind, 'policy': POLICY, 'status': 'worker_failed', 'command': command}
        receipt['workers'][label] = row
        worker_env = dict(environment, TORCHINDUCTOR_CACHE_DIR=str(output / ('cache-' + label)))
        with log.open('xb') as handle:
            try:
                run = subprocess.run(command, env=worker_env, stdout=handle, stderr=subprocess.STDOUT,
                                     timeout=min(remaining, local_cap) if local_cap else remaining,
                                     check=False)
                row['returncode'] = run.returncode
            except subprocess.TimeoutExpired:
                row['timed_out'] = True
        row['log_sha256'] = sha(log)
        data = None
        if report.is_file():
            row['report_sha256'] = sha(report)
            data = json.loads(report.read_text())
            row['status'] = data.get('status', 'report_without_status')
            row['error'] = data.get('error')
        execution_path = report.with_suffix('.execution-policy.json')
        if execution_path.is_file():
            row['execution_policy_sha256'] = sha(execution_path)
            execution = json.loads(execution_path.read_text())
            row['strict_determinism_applied_before_cuda'] = (
                execution.get('deterministic_algorithms') is True
                and execution.get('deterministic_warn_only') is False
                and execution.get('inductor_deterministic') is True
                and execution.get('policy_applied_before_cuda_initialization') is True)
        save()
        return row, data

    try:
        if sha(args.validation_jsonl) != CORPUS:
            raise ValueError('Pinned public fixture checksum mismatch')
        receipt['corpus_sha256'] = CORPUS
        row, hardware = worker('hardware_probe', 'hardware', local_cap=60)
        if (row.get('returncode') != 0 or not hardware
                or hardware.get('torch') != '2.11.0+cu130'
                or 'RTX PRO 6000 Blackwell' not in (hardware.get('gpu') or '')
                or row.get('strict_determinism_applied_before_cuda') is not True):
            raise RuntimeError('Pinned supplemental hardware/software/determinism gate failed')
        receipt['hardware'] = {key: hardware[key] for key in ('torch', 'gpu', 'multi_processor_count')}
        row, native = worker('native_forward_only', 'native')
        native_complete = (row.get('returncode') == 0 and native is not None
                           and native.get('status') == 'diagnostic_complete'
                           and row.get('strict_determinism_applied_before_cuda') is True)
        receipt['candidate_native_admissible'] = bool(native_complete and native_admissible(native))
        replay_passes, replay_complete = [], True
        for step in (1, 2):
            capture = output / ('native_forward_only.step' + str(step) + '.scan.pt')
            expected = (native or {}).get('steps', {}).get(str(step), {}).get('capture_sha256')
            if not expected or not capture.is_file() or sha(capture) != expected:
                receipt['workers']['capture_replay_step' + str(step)] = {
                    'status': 'not_run', 'reason': 'Fresh native capture absent or identity not established'}
                replay_passes.append(False)
                replay_complete = False
                continue
            replay_row, replay = worker('capture_replay_step' + str(step), 'replay', capture=capture)
            completed = (replay is not None and replay.get('status') == 'diagnostic_complete'
                         and not replay.get('error') and replay_row.get('strict_determinism_applied_before_cuda') is True)
            replay_complete = replay_complete and completed
            identities = (replay or {}).get('identity_checks', {})
            replay_passes.append(bool(completed and replay_row.get('returncode') == 0
                                      and replay.get('parity', {}).get('pass') is True
                                      and replay.get('capture_sha256') == expected
                                      and replay.get('capture_provenance', {}).get('step') == step
                                      and replay.get('policy') == POLICY
                                      and bool(identities) and all(v is True for v in identities.values())))
        receipt['candidate_capture_admissible'] = all(replay_passes)
        admitted = receipt['candidate_native_admissible'] and receipt['candidate_capture_admissible']
        qualification_complete = True
        if not admitted:
            receipt['qualification_skipped_reason'] = 'Native exact controls/parity and both real-capture exact replays must all pass'
        else:
            receipt['candidate_selected'] = POLICY
            gate_results = []
            for arm, gain in ARMS:
                gate_row, gate = worker('qualification_' + arm + '-' + str(gain), 'qualification', arm, gain)
                completed = (gate_row.get('returncode') in (0, 1) and gate is not None
                             and gate.get('status') in ('pass', 'failed') and not gate.get('error')
                             and gate_row.get('strict_determinism_applied_before_cuda') is True)
                qualification_complete = qualification_complete and completed
                gate_results.append(bool(completed and gate_row.get('returncode') == 0 and gate['status'] == 'pass'))
            receipt['secondary_blackwell_five_arm_qualification_passed'] = all(gate_results)
        receipt['status'] = 'diagnostic_complete' if native_complete and replay_complete and qualification_complete else 'diagnostic_failed'
    except Exception as error:
        receipt['error'] = type(error).__name__ + ': ' + str(error)
    finally:
        receipt['files'] = {path.name: sha(path) for path in output.iterdir()
                            if path.is_file() and path.name != 'CAMPAIGN.json'}
        save()
        print(json.dumps(receipt, indent=2, allow_nan=False), flush=True)
    return 0 if receipt['status'] == 'diagnostic_complete' else 1


if __name__ == '__main__':
    sys.exit(main())
