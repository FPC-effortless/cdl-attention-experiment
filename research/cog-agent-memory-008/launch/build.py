"""Freeze the existing006/008 scientific bytes and reviewed GPU launch adapter."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


baseline = json.loads((ROOT/'cog_agent_memory_006/launch/BUILD_RECEIPT.json').read_text())
source = {}
for name, digest in baseline['source_hashes'].items():
    path = ROOT/name
    if sha(path) != digest:
        raise ValueError(f'Frozen006 source drift: {name}')
    source[name] = path
frozen = json.loads((HERE.parent/'SOURCE_SHA256.json').read_text())
for name, digest in frozen.items():
    path = HERE.parent/name
    if sha(path) != digest:
        raise ValueError(f'Frozen008 source drift: {name}')
    source[str(path.relative_to(ROOT))] = path
for name in ('gpu_preflight.py', 'qualify_completed.py', 'BASELINE_CHECKPOINTS.json'):
    path = HERE/name
    source[str(path.relative_to(ROOT))] = path
payload = {name: path.read_text() for name, path in source.items()}
for name, content in payload.items():
    if name.endswith('.py'):
        compile(content, name, 'exec')
raw = gzip.compress(json.dumps(payload, sort_keys=True).encode(), mtime=0)
digest = hashlib.sha256(raw).hexdigest()
run = (HERE/'driver_template.py').read_text().replace('__PAYLOAD__', base64.b64encode(raw).decode()).replace('__DIGEST__', digest)
compile(run, 'run.py', 'exec')
(HERE/'run.py').write_text(run)
receipt = dict(status='prepared_not_submitted', payload_sha256=digest, run_sha256=sha(HERE/'run.py'),
               metadata_sha256=sha(HERE/'kernel-metadata.json'),
               source_files={name: sha(path) for name, path in source.items()},
               provider_timeout_seconds=5400, internal_timeout_seconds=5100,
               conservative_max_gpu_seconds=10800, active_gpu=0, provider_gpu_count=2,
               private=True, paid_scaling=False, decisions_per_fit=2097152,
               planned_fits=2, runtime_mismatch_fallback_fits=4,
               prior_kernel_input='eweewee2/cog-agent-memory-006-60601')
(HERE/'BUILD_RECEIPT.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt, indent=2))
