"""Freeze reviewed source for a private Kaggle job. Does not submit."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
WORKSPACE=STUDY.parent

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    proof=json.loads((STUDY/'LOCAL_PREFLIGHT.json').read_text())
    assert proof['passed'] is True
    audit=json.loads((STUDY/'INDEPENDENT_AUDIT.json').read_text())
    assert audit['passed'] is True
    for name,digest in audit['source_hashes'].items():
        assert sha(STUDY/name)==digest,f'audited source changed: {name}'
    names=[str(p.relative_to(WORKSPACE)) for p in sorted(STUDY.glob('*.py'))]
    names += ['cog_agent_memory_006/PROTOCOL.md','cog_agent_memory_006/STUDY_MANIFEST.json','cog_agent_memory_005/records.py',
              'recovered/evidence/cog040_native_sparse_impl/checkpoint_adapter.py',
              'recovered/evidence/cog040_native_sparse_impl/grouped_ffn.py']
    names += [str(p.relative_to(WORKSPACE)) for p in sorted(
        (WORKSPACE/'recovered/evidence/cog040_native_sparse_impl/reference').rglob('*.py'))]
    required=['environment.py','observations.py','models.py','train.py','evaluate.py','launch_preflight.py']
    assert all((STUDY/name).is_file() for name in required)
    payload={name:(WORKSPACE/name).read_text() for name in names}
    raw=gzip.compress(json.dumps(payload,sort_keys=True).encode(),mtime=0)
    digest=hashlib.sha256(raw).hexdigest()
    script=(HERE/'driver_template.py').read_text().replace('__PAYLOAD_BASE64__',base64.b64encode(raw).decode()).replace('__PAYLOAD_SHA256__',digest)
    compile(script,str(HERE/'run.py'),'exec')
    (HERE/'run.py').write_text(script)
    receipt=dict(status='prepared_not_submitted',payload_sha256=digest,
                 source_hashes={name:hashlib.sha256(value.encode()).hexdigest() for name,value in payload.items()},
                 run_sha256=sha(HERE/'run.py'),metadata_sha256=sha(HERE/'kernel-metadata.json'),
                 local_preflight_sha256=sha(STUDY/'LOCAL_PREFLIGHT.json'),
                 independent_audit_sha256=sha(STUDY/'INDEPENDENT_AUDIT.json'),
                 provider_timeout_seconds=10800,conservative_max_gpu_seconds=21600,
                 seed=60601,arms=['cog','gru','mlp'],decisions_per_arm=2097152)
    (HERE/'BUILD_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='source_hashes'},indent=2))

if __name__=='__main__':
    main()
