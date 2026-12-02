"""Bounded private execution of the frozen COG agent-controller pilot."""
import base64
import concurrent.futures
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

PAYLOAD_BASE64 = '__PAYLOAD_BASE64__'
PAYLOAD_SHA256 = '__PAYLOAD_SHA256__'
ROOT = Path('/kaggle/temp/cog-agent-memory-006-source')
OUT = Path('/kaggle/working/cog-agent-memory-006')
START = time.monotonic()
SOFT_SECONDS = 9000
HARD_SECONDS = 10500
STOP = threading.Event()
LOCK = threading.Lock()
PROCESSES = {}
STATUS = dict(study='cog-agent-memory-006', phase='setup', start_unix=time.time(),
              provider_timeout_seconds=10800, source_payload_sha256=PAYLOAD_SHA256,
              requested_decisions_per_arm=2097152, arms=['cog', 'gru', 'mlp'],
              scientific_fits_started=0, final_panel_opened=False,
              claims='structured learned control, not raw-language agent capability')
OUT.mkdir(parents=True, exist_ok=True)

def atomic(path, data):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, indent=2)+'\n')
    tmp.replace(path)

def status(**changes):
    with LOCK:
        STATUS.update(changes)
        STATUS['wall_seconds'] = time.monotonic()-START
        atomic(OUT/'status.json', STATUS)

def stopped(signum, frame):
    STOP.set()

signal.signal(signal.SIGTERM, stopped)
signal.signal(signal.SIGINT, stopped)

def extract():
    raw = base64.b64decode(PAYLOAD_BASE64)
    assert hashlib.sha256(raw).hexdigest() == PAYLOAD_SHA256
    payload = json.loads(gzip.decompress(raw))
    hashes = {}
    with zipfile.ZipFile(OUT/'executed_source.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name, contents in payload.items():
            rel = Path(name)
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError('unsafe payload path')
            path = ROOT/rel
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(contents)
            hashes[name] = hashlib.sha256(contents.encode()).hexdigest()
            archive.write(path, name)
    atomic(OUT/'source_hashes.json', hashes)

def run(command, logname, env, timeout, key):
    with (OUT/logname).open('w') as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        with LOCK:
            PROCESSES[key] = process
        try:
            code = process.wait(timeout=max(1, timeout))
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                code = process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                code = process.wait()
            raise TimeoutError(f'{key} exceeded bounded runtime; exit {code}')
        finally:
            with LOCK:
                PROCESSES.pop(key,None)
    if code != 0:
        raise RuntimeError(f'{key} failed with exit code {code}; inspect {logname}')

def worker(gpu, arms, env):
    for arm in arms:
        remaining = SOFT_SECONDS-(time.monotonic()-START)
        if STOP.is_set() or remaining < 120:
            return
        with LOCK:
            STATUS['scientific_fits_started'] += 1
        status(**{f'gpu{gpu}':{'phase':'training','arm':arm}})
        child = env.copy()
        child['CUDA_VISIBLE_DEVICES'] = str(gpu)
        cmd = [sys.executable,'-u',str(ROOT/'cog_agent_memory_006/train.py'),
               '--arm',arm,'--output',str(OUT/'fits'/arm), '--seed','60601',
               '--decisions','2097152','--batch-size','16','--tbptt','128',
               '--device','cuda:0','--max-seconds',str(int(remaining-60))]
        run(cmd,f'{arm}.train.log',child,remaining,f'fit_{arm}')
        status(**{f'gpu{gpu}':{'phase':'worker_returned','arm':arm}})

def main():
    extract()
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError('This frozen experiment requires two CUDA GPUs; no CPU fallback')
    devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if any('T4' not in name for name in devices[:2]):
        raise RuntimeError(f'Unexpected accelerator devices: {devices}')
    status(phase='preflight', torch_version=torch.__version__, accelerators=devices)
    env = os.environ.copy()
    env['OMP_NUM_THREADS']='2'
    env['MKL_NUM_THREADS']='2'
    env['COG006_REFERENCE_DIR']=str(ROOT/'recovered/evidence/cog040_native_sparse_impl')
    # Same engineering checks on the actual device; no scientific fit on CPU.
    run([sys.executable,'-u',str(ROOT/'cog_agent_memory_006/launch_preflight.py'),
         '--output',str(OUT/'GPU_PREFLIGHT.json'),'--device','cuda:0'],
        'gpu_preflight.log',env,600,'preflight')
    status(phase='training')
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures=[executor.submit(worker,0,['cog'],env),
                 executor.submit(worker,1,['gru','mlp'],env)]
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except BaseException:
                STOP.set()
                with LOCK:
                    children=list(PROCESSES.values())
                for process in children:
                    if process.poll() is None:
                        process.terminate()
                raise
    remaining=HARD_SECONDS-(time.monotonic()-START)-60
    if remaining < 60 or STOP.is_set():
        status(phase='stopped_after_training',final_panel_opened=False)
        return
    # Evaluator verifies exact complete exposure and source identity before final.
    status(phase='evaluation_gate')
    cmd=[sys.executable,'-u',str(ROOT/'cog_agent_memory_006/evaluate.py'),
         '--checkpoints',*[str(OUT/'fits'/arm/'complete.pt') for arm in ['cog','gru','mlp']],
         '--output',str(OUT/'evaluation'),'--device','cuda:0','--panel','final',
         '--batch-size','16','--sessions-per-delay','16','--delays','0','64','256','1024','4096',
         '--max-seconds',str(int(remaining-30))]
    run(cmd,'evaluation.log',env,remaining,'evaluation')
    result_path=OUT/'evaluation/evaluation_results.json'
    evaluation=json.loads(result_path.read_text()) if result_path.exists() else {}
    complete=evaluation.get('complete') is True
    status(phase='driver_complete' if complete else 'evaluation_incomplete',
           evaluation_process_returned=True,evaluation_complete=complete,
           final_panel_opened=(OUT/'evaluation/panel_manifest.json').exists())

try:
    main()
except BaseException as error:
    STOP.set()
    with LOCK:
        children=list(PROCESSES.values())
    for process in children:
        if process.poll() is None:
            process.terminate()
    status(phase='error',error_type=type(error).__name__,error=str(error))
    traceback.print_exc()
    raise
finally:
    if (OUT/'evaluation/panel_manifest.json').exists():
        status(final_panel_opened=True)
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in OUT.rglob('*') if p.is_file() and p.name!='OUTPUT_SHA256.json'}
    atomic(OUT/'OUTPUT_SHA256.json',hashes)

