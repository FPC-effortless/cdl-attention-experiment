"""Frozen, bounded 008 loss-only GPU experiment; no network or paid scaling."""
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback
import zipfile

PAYLOAD_BASE64 = '__PAYLOAD__'
PAYLOAD_SHA256 = '__DIGEST__'
ROOT = Path('/kaggle/temp/cog-agent-memory-008-source')
OUT = Path('/kaggle/working/cog-agent-memory-008')
START = time.monotonic()
INTERNAL_SECONDS = 5100
TRAIN_SECONDS = 2700
STOP = threading.Event()
PROCESSES = {}
LOCK = threading.RLock()
STATUS = dict(study='cog-agent-memory-008', phase='setup', start_unix=time.time(),
              provider_timeout_seconds=5400, internal_timeout_seconds=5100,
              source_payload_sha256=PAYLOAD_SHA256, scientific_fits_started=0,
              final_panel_opened=False, final_panel_execution_started=False,
              requested_decisions_per_arm=2097152,
              claims='one-seed structured agent-control loss ablation; no language-agent claim')
OUT.mkdir(parents=True, exist_ok=True)


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2)+'\n')
    tmp.replace(path)


def status(**changes):
    with LOCK:
        STATUS.update(changes)
        STATUS['wall_seconds'] = time.monotonic()-START
        atomic(OUT/'status.json', STATUS)
        print(json.dumps(STATUS), flush=True)


def terminate_all():
    STOP.set()
    with LOCK:
        children = list(PROCESSES.values())
    for process in children:
        if process.poll() is None:
            process.terminate()


def stopped(signum, frame):
    terminate_all()


signal.signal(signal.SIGTERM, stopped)
signal.signal(signal.SIGINT, stopped)


def watchdog():
    if not STOP.wait(INTERNAL_SECONDS):
        status(phase='internal_deadline_reached')
        terminate_all()


def extract():
    raw = base64.b64decode(PAYLOAD_BASE64)
    if hashlib.sha256(raw).hexdigest() != PAYLOAD_SHA256:
        raise RuntimeError('Payload digest mismatch')
    payload = json.loads(gzip.decompress(raw))
    hashes = {}
    with zipfile.ZipFile(OUT/'executed_source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, contents in payload.items():
            rel = Path(name)
            if rel.is_absolute() or '..' in rel.parts:
                raise RuntimeError('Unsafe payload path')
            path = ROOT/rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents)
            hashes[name] = hashlib.sha256(contents.encode()).hexdigest()
            archive.write(path, name)
    atomic(OUT/'source_hashes.json', hashes)
    specification = json.loads((ROOT/'cog_agent_memory_008/future_panel.json').read_text())
    canonical = json.dumps(specification['specs'], sort_keys=True, separators=(',', ':')).encode()
    if hashlib.sha256(canonical).hexdigest() != '7552916b52f5c3ead5ba5625b21c5a5c718f260961e1051edb862c17a5a161a6':
        raise RuntimeError('Prospective seed specification drift')


def run(command, logname, env, timeout, key):
    if STOP.is_set() or timeout <= 1:
        raise TimeoutError('Global execution budget exhausted')
    with (OUT/logname).open('w') as log:
        process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        with LOCK:
            PROCESSES[key] = process
        def tee():
            for line in process.stdout:
                log.write(line); log.flush()
                print(f'[{key}] {line}', end='', flush=True)
        reader = threading.Thread(target=tee, daemon=True)
        reader.start()
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait()
            raise TimeoutError(f'{key} exceeded its bounded runtime')
        finally:
            reader.join(timeout=10)
            with LOCK:
                PROCESSES.pop(key, None)
        if code != 0:
            raise RuntimeError(f'{key} failed with exit code {code}')


def main():
    extract()
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError('Expected the requested two-T4 provider shape; no CPU fallback')
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if any('T4' not in name for name in devices[:2]):
        raise RuntimeError(f'Unexpected devices {devices}')
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='0',
               CUBLAS_WORKSPACE_CONFIG=':4096:8',
               COG006_REFERENCE_DIR=str(ROOT/'recovered/evidence/cog040_native_sparse_impl'))
    status(phase='gpu_preflight', devices=devices, active_gpu=0)
    run([sys.executable, '-u', str(ROOT/'cog_agent_memory_008/launch/gpu_preflight.py'),
         '--output', str(OUT/'GPU_PREFLIGHT.json'), '--device', 'cuda:0'],
        'preflight.log', env, 300, 'preflight')
    gate = json.loads((OUT/'GPU_PREFLIGHT.json').read_text())
    reuse = gate['reuse_original_controls']
    paths = {arm+'_original': path for arm, path in gate['baseline_paths'].items()} if reuse else {}
    schedule = [('cog', 'balanced_payload'), ('gru', 'balanced_payload')]
    if not reuse:
        schedule = [('cog', 'original'), ('gru', 'original')] + schedule
    status(phase='training', reuse_original_controls=reuse,
           planned_fits=[arm+'_'+regime for arm, regime in schedule])
    for arm, regime in schedule:
        remaining = TRAIN_SECONDS-(time.monotonic()-START)
        if remaining < 120 or STOP.is_set():
            raise TimeoutError('Training budget exhausted before all preregistered fits completed')
        name = arm+('_balanced' if regime == 'balanced_payload' else '_original')
        fit_out = OUT/'fits'/name
        status(active_fit=name, scientific_fits_started=STATUS['scientific_fits_started']+1)
        run([sys.executable, '-u', str(ROOT/'cog_agent_memory_008/train_repair.py'),
             '--arm', arm, '--loss-regime', regime, '--output', str(fit_out),
             '--device', 'cuda:0', '--max-seconds', str(max(1, remaining-30))],
            name+'.train.log', env, remaining, name)
        result = json.loads((fit_out/'training_result.json').read_text())
        if not result['complete'] or result['events'] != 2097152 or result['updates'] != 1706:
            raise RuntimeError(f'Fit {name} did not complete common exposure')
        paths[name] = str(fit_out/'complete.pt')
    # The unchanged evaluator validates ALL four identities/corpora/runtime
    # before it reads or executes the prospective panel.
    remaining = INTERNAL_SECONDS-(time.monotonic()-START)-60
    if remaining < 120 or STOP.is_set():
        raise TimeoutError('Insufficient evaluation budget')
    atomic(OUT/'comparison_checkpoints.json', paths)
    status(phase='evaluation_gate', active_fit=None)
    run([sys.executable, '-u', str(ROOT/'cog_agent_memory_008/launch/qualify_completed.py'),
         '--paths', str(OUT/'comparison_checkpoints.json'), '--output', str(OUT/'QUALIFICATION.json')],
        'qualification.log', env, min(120, remaining), 'qualification')
    remaining = INTERNAL_SECONDS-(time.monotonic()-START)-60
    status(phase='evaluation', all_four_qualified=True,
           final_panel_execution_started=True, final_panel_opened=None)
    command = [sys.executable, '-u', str(ROOT/'cog_agent_memory_008/evaluate_repair.py')]
    for name in ('cog_original', 'gru_original', 'cog_balanced', 'gru_balanced'):
        command += ['--'+name.replace('_', '-'), paths[name]]
    command += ['--output', str(OUT/'evaluation'), '--device', 'cuda:0', '--max-seconds', str(remaining-30)]
    run(command, 'evaluation.log', env, remaining, 'evaluation')
    result = json.loads((OUT/'evaluation/comparison.json').read_text())
    complete = result['complete'] and len(result['arms']) == 4
    status(phase='driver_complete' if complete else 'evaluation_incomplete',
           evaluation_complete=complete, final_panel_opened=bool(result.get('arms')))


threading.Thread(target=watchdog, daemon=True).start()
try:
    main()
except BaseException as error:
    terminate_all()
    status(phase='error', error_type=type(error).__name__, error=str(error))
    traceback.print_exc()
    raise
finally:
    terminate_all()
    observed = bool(list((OUT/'evaluation').glob('*_delay*.json')))
    status(final_panel_opened=True if observed else (None if STATUS['final_panel_execution_started'] else False),
           completed_evaluation_cells_observed=observed, driver_returned=True)
    hashes = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in OUT.rglob('*') if p.is_file() and p.name != 'OUTPUT_SHA256.json'}
    atomic(OUT/'OUTPUT_SHA256.json', hashes)
