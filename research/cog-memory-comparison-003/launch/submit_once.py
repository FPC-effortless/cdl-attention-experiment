"""Submit the frozen new private kernel once; preserve response before polling."""
from pathlib import Path
import argparse,hashlib,json,time

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[1]
REF='eweewee2/cog-native-memory-compare-003-9401'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def atomic(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--submit',action='store_true');args=parser.parse_args()
    build=json.loads((HERE/'BUILD_RECEIPT.json').read_text())
    assert sha(HERE/'run.py')==build['run_sha256']
    assert sha(HERE/'kernel-metadata.json')==build['metadata_sha256']
    for name,digest in build['source_hashes'].items():
        assert sha(WORKSPACE/name)==digest,f'frozen source changed: {name}'
    meta=json.loads((HERE/'kernel-metadata.json').read_text())
    assert meta['id']==REF and meta['is_private'] is True
    assert meta['kernel_sources']==['eweewee2/cog040-tinystories-replication-8242-001']
    assert meta['enable_gpu'] is True and not meta['enable_tpu']
    if not args.submit:
        print(json.dumps({'verified':True,'submitted':False,'run_sha256':build['run_sha256']}));return
    if (HERE/'SUBMISSION_ATTEMPT.json').exists():raise RuntimeError('A submission was already attempted; inspect custody before doing anything else.')
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();api.authenticate()
    found=api.kernels_list(mine=True,search='cog-native-memory-compare-003-9401',page_size=100) or []
    assert not any(r is not None and r.ref==REF for r in found),'Target slug already exists'
    quota=api.quota_view();gpu=quota.gpu_quota
    observed={'observed_unix':time.time(),'allowed_seconds':gpu.total_time_allowed.total_seconds(),
        'used_seconds':gpu.time_used.total_seconds(),'reserved_seconds':gpu.time_reserved.total_seconds(),
        'pay_to_scale_enabled':gpu.is_pay_to_scale_enabled,'quota_refresh_time':str(quota.quota_refresh_time)}
    observed['remaining_seconds']=observed['allowed_seconds']-observed['used_seconds']-observed['reserved_seconds']
    atomic(HERE/'PRE_SUBMIT_QUOTA.json',observed)
    assert not observed['pay_to_scale_enabled'],'This study does not authorize paid scaling'
    assert observed['remaining_seconds']>=32400,'Insufficient free quota for conservative two-GPU timeout charge'
    attempt={'phase':'submission_attempted_response_not_yet_received','attempt_unix':time.time(),
        'kernel_ref':REF,'source_payload_sha256':build['payload_sha256'],'run_sha256':build['run_sha256'],
        'provider_timeout_seconds':16200,'requested_accelerator_shape':'NvidiaTeslaT4',
        'status_does_not_establish_optimizer_updates':True}
    with (HERE/'SUBMISSION_ATTEMPT.json').open('x') as f:f.write(json.dumps(attempt,indent=2)+'\n')
    try:
        response=api.kernels_push(str(HERE),timeout='16200',acc='NvidiaTeslaT4',no_run=False)
    except BaseException as error:
        atomic(HERE/'SUBMISSION_UNCERTAIN.json',dict(attempt,error_type=type(error).__name__,
            instruction='Do not automatically retry; inspect account kernel state to determine whether submission committed.'))
        raise
    receipt=dict(attempt,phase='submission_response_received',response_unix=time.time(),
        ref=response.ref,url=response.url,version_number=response.version_number,kernel_id=response.kernel_id,
        error=response.error,invalid_tags=response.invalid_tags,invalid_dataset_sources=response.invalid_dataset_sources,
        invalid_kernel_sources=response.invalid_kernel_sources,invalid_competition_sources=response.invalid_competition_sources,
        invalid_model_sources=response.invalid_model_sources)
    # This write deliberately precedes any status poll or artifact upload.
    atomic(HERE/'LAUNCH_RECEIPT.json',receipt)
    print(json.dumps(receipt,indent=2),flush=True)
    assert not response.error and response.version_number>0 and response.kernel_id>0

if __name__=='__main__':main()
