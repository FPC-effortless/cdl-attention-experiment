"""Private009 GPU-only validation/benchmark; bounded runtime, no model fitting."""
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile

PAYLOAD = '__PAYLOAD__'
DIGEST = '__DIGEST__'
ROOT = Path('/kaggle/temp/cog-pair-free-009-source')
OUT = Path('/kaggle/working/cog-pair-free-009')
OUT.mkdir(parents=True, exist_ok=True)
START = time.monotonic()
INTERNAL_SECONDS = 750
CHILD = None
STATUS = dict(study='cog-pair-free-009', phase='setup', source_payload_sha256=DIGEST,
              provider_timeout_seconds=900, internal_timeout_seconds=750,
              conservative_max_gpu_seconds=1800, scientific_model_fits=0,
              optimizer_updates=0, cuda_backward_available=False)


def atomic(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def status(**changes):
    STATUS.update(changes)
    STATUS['wall_seconds'] = time.monotonic()-START
    atomic(OUT/'status.json', STATUS)
    print(json.dumps(STATUS), flush=True)


def stop(signum, frame):
    if CHILD is not None and CHILD.poll() is None:
        CHILD.terminate()
    raise TimeoutError('Provider requested termination')


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)


try:
    raw = base64.b64decode(PAYLOAD)
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise RuntimeError('Frozen source payload digest differs')
    payload = json.loads(gzip.decompress(raw))
    hashes = {}
    with zipfile.ZipFile(OUT/'executed_source.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, contents in payload.items():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts:
                raise RuntimeError('Invalid source path')
            path = ROOT/relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents)
            hashes[name] = hashlib.sha256(contents.encode()).hexdigest()
            archive.write(path, name)
    atomic(OUT/'SOURCE_SHA256.json', hashes)
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        raise RuntimeError('Expected the requested two-T4 provider allocation; no CPU fallback')
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if any('T4' not in name for name in devices[:2]):
        raise RuntimeError('Unexpected accelerator type')
    cache = tempfile.mkdtemp(prefix='cog009-triton-', dir='/kaggle/temp')
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               CUBLAS_WORKSPACE_CONFIG=':4096:8', TRITON_INTERPRET='0', TRITON_CACHE_DIR=cache,
               COG009_NATIVE=str(ROOT/'native/model.py'),
               COG009_SERIAL=str(ROOT/'cog_pair_free_007/pair_free_delta.py'))
    # Reserve30 seconds inside the internal budget for termination, log-reader
    # completion and artifact status. The provider900-second limit is hard.
    remaining = INTERNAL_SECONDS-(time.monotonic()-START)-30
    if remaining < 120:
        raise TimeoutError('Setup consumed the declared execution budget')
    study_seconds = min(690., remaining-30)
    status(phase='gpu_correctness_then_benchmark', devices=devices, active_gpu=0,
           benchmark_soft_seconds=study_seconds, torch=torch.__version__)
    command = [sys.executable, '-u', str(ROOT/'cog_pair_free_009/gpu_benchmark.py'),
               '--output', str(OUT/'measurements'), '--device', 'cuda:0',
               '--max-seconds', str(study_seconds)]
    with (OUT/'benchmark.log').open('w') as log:
        CHILD = subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1)
        def tee():
            for line in CHILD.stdout:
                log.write(line); log.flush(); print(line, end='', flush=True)
        reader = threading.Thread(target=tee, daemon=True)
        reader.start()
        try:
            returncode = CHILD.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            CHILD.terminate()
            try:
                CHILD.wait(timeout=10)
            except subprocess.TimeoutExpired:
                CHILD.kill(); CHILD.wait()
            raise TimeoutError('Internal 750-second execution budget reached')
        finally:
            reader.join(timeout=5)
        if returncode != 0:
            raise RuntimeError(f'Validation/benchmark child failed with exit code {returncode}')
    result = json.loads((OUT/'measurements/RESULTS.json').read_text())
    complete = (result['complete'] and result['all_correctness_gates_passed']
                and len(result['cells']) == 18 and len(result['raw_trials']) == 144)
    status(phase='complete' if complete else 'benchmark_incomplete',
           measurements_complete=complete, completed_cells=len(result['cells']),
           all_correctness_gates_passed=result['all_correctness_gates_passed'])
except BaseException as error:
    status(phase='error', measurements_complete=False,
           error_type=type(error).__name__, error=str(error))
    traceback.print_exc()
    raise
finally:
    if CHILD is not None and CHILD.poll() is None:
        CHILD.terminate()
        try:
            CHILD.wait(timeout=10)
        except subprocess.TimeoutExpired:
            CHILD.kill(); CHILD.wait()
    hashes = {str(path.relative_to(OUT)):hashlib.sha256(path.read_bytes()).hexdigest()
              for path in OUT.rglob('*') if path.is_file() and path.name != 'OUTPUT_SHA256.json'}
    atomic(OUT/'OUTPUT_SHA256.json', hashes)
