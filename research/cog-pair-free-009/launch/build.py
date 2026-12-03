"""Freeze the reviewed009 inference-only study; never submit a provider job."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = HERE.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


for filename in ('CPU_CHECKS.json', 'OFFLINE_COMPILE.json', 'INTERPRETER_CHECKS.json'):
    if not json.loads((STUDY/filename).read_text())['passed']:
        raise RuntimeError(f'Prerequisite engineering check did not pass: {filename}')
if json.loads((STUDY/'OFFLINE_COMPILE.json').read_text())['source_sha256'] != sha(STUDY/'fused_forward.py'):
    raise RuntimeError('Fused source changed after offline compilation')
interpreted = json.loads((STUDY/'INTERPRETER_CHECKS.json').read_text())
for name, digest in interpreted['sources'].items():
    if sha(STUDY/name) != digest:
        raise RuntimeError('Interpreted source has changed')
source = {f'cog_pair_free_009/{name}':STUDY/name for name in
          ('fused_forward.py', 'reference.py', 'gpu_validate.py', 'gpu_benchmark.py', 'SCHEDULE.json')}
source['cog_pair_free_007/pair_free_delta.py'] = ROOT/'cog_pair_free_007/pair_free_delta.py'
source['native/model.py'] = ROOT/'recovered/evidence/cog040_native_sparse_impl/reference/cog040_lr_bridge/model.py'
if sha(source['native/model.py']) != 'eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8':
    raise RuntimeError('Native reference changed')
if sha(source['cog_pair_free_007/pair_free_delta.py']) != 'a3c6efd8248c72d5c1853d15592a983648b6e3c11bd204591eeb33edf2f27622':
    raise RuntimeError('Eager serial reference changed')
payload = {name:path.read_text() for name, path in source.items()}
for name, contents in payload.items():
    if name.endswith('.py'):
        compile(contents, name, 'exec')
raw = gzip.compress(json.dumps(payload, sort_keys=True).encode(), mtime=0)
digest = hashlib.sha256(raw).hexdigest()
driver = (HERE/'driver_template.py').read_text().replace('__PAYLOAD__', base64.b64encode(raw).decode()).replace('__DIGEST__', digest)
compile(driver, 'run.py', 'exec')
(HERE/'run.py').write_text(driver)
receipt = dict(status='prepared_not_submitted', payload_sha256=digest,
               run_sha256=sha(HERE/'run.py'), metadata_sha256=sha(HERE/'kernel-metadata.json'),
               source_files={str(path.relative_to(ROOT)):sha(path) for path in source.values()},
               payload_files={name:sha(path) for name, path in source.items()},
               schedule_sha256=sha(STUDY/'SCHEDULE.json'), provider_timeout_seconds=900,
               internal_timeout_seconds=750, benchmark_soft_seconds=690,
               conservative_max_gpu_seconds=1800, active_gpu=0, provider_gpu_count=2,
               expected_cells=18, raw_warmup_and_recorded_trials=144,
               private=True, paid_scaling=False, scientific_model_fits=0,
               optimizer_updates=0, cuda_backward_available=False)
(HERE/'BUILD_RECEIPT.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt, indent=2))
