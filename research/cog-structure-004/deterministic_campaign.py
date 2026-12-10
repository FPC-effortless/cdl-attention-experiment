"""Bounded deterministic native isolation and conditional five-arm qualification."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


CORPUS = '002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca'
MODES = ('default', 'no_contraction', 'aot_eager')
CANDIDATE_PRIORITY = ('no_contraction', 'aot_eager')
ARMS = (('native', 0.), ('anisotropic', 0.), ('anisotropic', .2), ('rotation', 0.), ('rotation', .2))


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def admissible(candidate):
    flags = ('native_two_update_parity', 'eager_exact_repeatability', 'identical_gradient_replay_exact')
    steps = candidate.get('steps', {})
    return (candidate.get('status') == 'diagnostic_complete'
            and candidate.get('execution_environment', {}).get('deterministic_algorithms') is True
            and candidate.get('initial_alignment', {}).get('pass') is True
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
    worker_script = Path(__file__).with_name('deterministic_worker.py').resolve()
    receipt = {
        'schema_version': 1, 'status': 'diagnostic_failed',
        'scope': 'strict deterministic three-mode native isolation; conditional unchanged five-arm gate',
        'hardware_scope': 'secondary_blackwell', 'original_t4_reproduction': False,
        'qualification_passed': False, 'secondary_blackwell_five_arm_qualification_passed': False,
        'full_training_started': False, 'wall_seconds': args.wall_seconds,
        'deterministic_algorithms': True, 'deterministic_warn_only': False,
        'compiler_modes': list(MODES), 'candidate_priority': list(CANDIDATE_PRIORITY),
        'qualification_arms': [{'arm': arm, 'gain': gain} for arm, gain in ARMS],
        'candidate_selected': None, 'candidate_admissibility': {}, 'workers': {},
        'campaign_source_sha256': sha(Path(__file__)), 'worker_source_sha256': sha(worker_script),
        'architecture_optimizer_data_tolerances_changed': False,
    }
    environment = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')

    def save():
        receipt['elapsed_seconds'] = time.monotonic() - started
        (output / 'CAMPAIGN.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')

    def worker(label, kind, compiler_mode='default', arm='native', gain=0., local_cap=None):
        remaining = args.wall_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError('Campaign wall cap exhausted')
        report, log = output / (label + '.json'), output / (label + '.log')
        command = [sys.executable, str(worker_script), '--kind', kind,
                   '--compiler-mode', compiler_mode, '--output', str(report)]
        if kind != 'hardware':
            command += ['--validation-jsonl', str(args.validation_jsonl.resolve())]
        if kind == 'qualification':
            command += ['--arm', arm, '--gain', str(gain)]
        row = {'kind': kind, 'compiler_mode': compiler_mode, 'status': 'worker_failed',
               'command': command, 'strict_determinism_requested': True}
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
        policy = report.with_suffix('.execution-policy.json')
        if policy.is_file():
            row['execution_policy_sha256'] = sha(policy)
            policy_data = json.loads(policy.read_text())
            row['strict_determinism_applied_before_cuda'] = (
                policy_data.get('deterministic_algorithms') is True
                and policy_data.get('deterministic_warn_only') is False
                and policy_data.get('policy_applied_before_cuda_initialization') is True)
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
            raise RuntimeError('Pinned supplemental Blackwell/PyTorch/determinism hardware gate failed')
        receipt['hardware'] = {'torch': hardware['torch'], 'gpu': hardware['gpu'],
                               'multi_processor_count': hardware['multi_processor_count']}
        native_complete = True
        for mode in MODES:
            row, data = worker('native_deterministic_' + mode, 'native', mode)
            complete = (row.get('returncode') == 0 and row.get('status') == 'diagnostic_complete'
                        and row.get('strict_determinism_applied_before_cuda') is True)
            native_complete = native_complete and complete
            receipt['candidate_admissibility'][mode] = bool(complete and data and admissible(data))
            save()
        selected = next((mode for mode in CANDIDATE_PRIORITY
                         if receipt['candidate_admissibility'].get(mode) is True), None)
        receipt['candidate_selected'] = selected
        qualification_complete = True
        if selected is None:
            receipt['qualification_skipped_reason'] = 'No predeclared candidate passed native parity and exact controls'
        else:
            gate_results = []
            for arm, gain in ARMS:
                label = 'qualification_' + arm + '-' + str(gain)
                row, data = worker(label, 'qualification', selected, arm, gain)
                completed = (row.get('returncode') in (0, 1) and data is not None
                             and data.get('status') in ('pass', 'failed') and not data.get('error')
                             and row.get('strict_determinism_applied_before_cuda') is True)
                qualification_complete = qualification_complete and completed
                gate_results.append(bool(completed and row.get('returncode') == 0 and data['status'] == 'pass'))
            receipt['secondary_blackwell_five_arm_qualification_passed'] = all(gate_results)
        receipt['status'] = 'diagnostic_complete' if native_complete and qualification_complete else 'diagnostic_failed'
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
