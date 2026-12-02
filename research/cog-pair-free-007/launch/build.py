"""Freeze the exact reviewed operator implementations and measurement script."""
import base64,gzip,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
result=json.loads((HERE.parent/'RESULTS.json').read_text())
assert result['passed'] is True
for name,digest in result['source_hashes'].items():
    assert sha(HERE.parent/name)==digest
source={'cog_pair_free_007/pair_free_delta.py':HERE.parent/'pair_free_delta.py',
        'cog_pair_free_007/gpu_measure.py':HERE.parent/'gpu_measure.py',
        'cog_agent_memory_004/indexed_memory.py':ROOT/'cog_agent_memory_004/indexed_memory.py',
        'native/model.py':ROOT/'recovered/evidence/cog040_native_sparse_impl/reference/cog040_lr_bridge/model.py'}
assert sha(source['native/model.py'])==result['reference_sha256']
payload={name:p.read_text() for name,p in source.items()}
for name,code in payload.items():compile(code,name,'exec')
raw=gzip.compress(json.dumps(payload,sort_keys=True).encode(),mtime=0)
digest=hashlib.sha256(raw).hexdigest()
run=(HERE/'driver_template.py').read_text().replace('__PAYLOAD__',base64.b64encode(raw).decode()).replace('__DIGEST__',digest)
compile(run,'run.py','exec');(HERE/'run.py').write_text(run)
receipt=dict(status='prepared_not_submitted',payload_sha256=digest,run_sha256=sha(HERE/'run.py'),
    metadata_sha256=sha(HERE/'kernel-metadata.json'),source_files={str(p.relative_to(ROOT)):sha(p) for p in source.values()},
    provider_timeout_seconds=900,conservative_max_gpu_seconds=1800,scientific_model_fits=0)
(HERE/'BUILD_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
