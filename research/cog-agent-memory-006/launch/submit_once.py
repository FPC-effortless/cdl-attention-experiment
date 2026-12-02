"""Verify frozen bytes, check free quota, submit once and save identity first."""
import argparse
import hashlib
import json
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[1]
REF='eweewee2/cog-agent-memory-006-60601'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def atomic(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n')
    tmp.replace(path)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--submit',action='store_true')
    args=parser.parse_args()
    build=json.loads((HERE/'BUILD_RECEIPT.json').read_text())
    assert sha(HERE/'run.py')==build['run_sha256']
    assert sha(HERE/'kernel-metadata.json')==build['metadata_sha256']
    for name,digest in build['source_hashes'].items():
        assert sha(WORKSPACE/name)==digest,f'frozen source changed: {name}'
    metadata=json.loads((HERE/'kernel-metadata.json').read_text())
    assert metadata['id']==REF and metadata['is_private'] is True
    assert metadata['enable_internet'] is False and metadata['enable_gpu'] is True
    assert all(not metadata[key] for key in ['kernel_sources','dataset_sources','model_sources','competition_sources'])
    if not args.submit:
        print(json.dumps(dict(verified=True,submitted=False,run_sha256=build['run_sha256'])))
        return
    if (HERE/'SUBMISSION_ATTEMPT.json').exists():
        raise RuntimeError('An attempt is already recorded; inspect remote state. Never automatically resubmit.')
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi()
    api.authenticate()
    found=api.kernels_list(mine=True,search='cog-agent-memory-006-60601',page_size=100) or []
    assert not any(item is not None and item.ref==REF for item in found),'Slug already exists'
    quota=api.quota_view()
    gpu=quota.gpu_quota
    observed=dict(observed_unix=time.time(),allowed_seconds=gpu.total_time_allowed.total_seconds(),
                  used_seconds=gpu.time_used.total_seconds(),reserved_seconds=gpu.time_reserved.total_seconds(),
                  paid_scaling=gpu.is_pay_to_scale_enabled,quota_refresh_time=str(quota.quota_refresh_time))
    observed['remaining_seconds']=observed['allowed_seconds']-observed['used_seconds']-observed['reserved_seconds']
    atomic(HERE/'PRE_SUBMIT_QUOTA.json',observed)
    assert not observed['paid_scaling'],'No paid scaling authorized'
    assert observed['remaining_seconds']>=21600,'Insufficient free quota for two-GPU maximum charge'
    attempt=dict(phase='submission_attempted_response_not_received',attempt_unix=time.time(),
                 kernel_ref=REF,run_sha256=build['run_sha256'],payload_sha256=build['payload_sha256'],
                 provider_timeout_seconds=10800,conservative_max_gpu_seconds=21600)
    with (HERE/'SUBMISSION_ATTEMPT.json').open('x') as handle:
        handle.write(json.dumps(attempt,indent=2)+'\n')
    try:
        response=api.kernels_push(str(HERE),timeout='10800',acc='NvidiaTeslaT4',no_run=False)
    except BaseException as error:
        atomic(HERE/'SUBMISSION_UNCERTAIN.json',dict(attempt,error_type=type(error).__name__,
            instruction='Do not retry; inspect account state before deciding whether submission committed.'))
        raise
    receipt=dict(attempt,phase='submission_response_received',response_unix=time.time(),
                 ref=response.ref,url=response.url,version_number=response.version_number,
                 kernel_id=response.kernel_id,error=response.error,
                 invalid_tags=response.invalid_tags,invalid_dataset_sources=response.invalid_dataset_sources,
                 invalid_kernel_sources=response.invalid_kernel_sources,
                 invalid_competition_sources=response.invalid_competition_sources,
                 invalid_model_sources=response.invalid_model_sources)
    atomic(HERE/'LAUNCH_RECEIPT.json',receipt)
    print(json.dumps(receipt,indent=2),flush=True)
    assert not response.error and response.version_number>0 and response.kernel_id>0

if __name__=='__main__':
    main()
