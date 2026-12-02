"""Single private submission with quota allowance for the already running006."""
import argparse,hashlib,json,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REF='eweewee2/cog-pair-free-007-operator'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(path,data):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)
parser=argparse.ArgumentParser();parser.add_argument('--submit',action='store_true');args=parser.parse_args()
b=json.loads((HERE/'BUILD_RECEIPT.json').read_text())
assert sha(HERE/'run.py')==b['run_sha256'] and sha(HERE/'kernel-metadata.json')==b['metadata_sha256']
for name,digest in b['source_files'].items():assert sha(ROOT/name)==digest
if not args.submit:
    print(json.dumps(dict(verified=True,submitted=False)));raise SystemExit()
assert not (HERE/'SUBMISSION_ATTEMPT.json').exists(),'Inspect existing attempt before any retry'
from kaggle.api.kaggle_api_extended import KaggleApi
api=KaggleApi();api.authenticate()
found=api.kernels_list(mine=True,search='cog-pair-free-007-operator',page_size=100) or []
assert not any(x is not None and x.ref==REF for x in found),'Slug already exists'
quota=api.quota_view();gpu=quota.gpu_quota
remaining=gpu.total_time_allowed.total_seconds()-gpu.time_used.total_seconds()-gpu.time_reserved.total_seconds()
prior=json.loads((ROOT/'cog_agent_memory_006/launch/LAUNCH_RECEIPT.json').read_text())
prior_status=str(api.kernels_status('eweewee2/cog-agent-memory-006-60601/1').status)
ongoing=any(x in prior_status for x in ('RUNNING','QUEUED'))
# Reserve the full remaining two-GPU timeout, beyond any already reserved quota.
allowance=2*max(0,prior['provider_timeout_seconds']-(time.time()-prior['attempt_unix'])) if ongoing else 0
receipt=dict(observed_unix=time.time(),remaining_seconds=remaining,paid_scaling=gpu.is_pay_to_scale_enabled,
    prior006_status=prior_status,prior006_remaining_conservative_gpu_seconds=allowance,
    this_job_conservative_max_gpu_seconds=1800)
atomic(HERE/'PRE_SUBMIT_QUOTA.json',receipt)
assert not gpu.is_pay_to_scale_enabled and remaining>=allowance+1800,'Insufficient free quota or paid scaling enabled'
attempt=dict(phase='attempt_before_response',kernel_ref=REF,attempt_unix=time.time(),
    run_sha256=b['run_sha256'],provider_timeout_seconds=900,conservative_max_gpu_seconds=1800)
with (HERE/'SUBMISSION_ATTEMPT.json').open('x') as f:f.write(json.dumps(attempt,indent=2)+'\n')
try:r=api.kernels_push(str(HERE),timeout='900',acc='NvidiaTeslaT4',no_run=False)
except BaseException as e:
    atomic(HERE/'SUBMISSION_UNCERTAIN.json',dict(attempt,error_type=type(e).__name__,instruction='Inspect provider state; never automatically retry'));raise
receipt=dict(attempt,phase='response_received',response_unix=time.time(),ref=r.ref,url=r.url,
    version_number=r.version_number,kernel_id=r.kernel_id,error=r.error)
atomic(HERE/'LAUNCH_RECEIPT.json',receipt)
print(json.dumps(receipt,indent=2));assert not r.error and r.kernel_id>0 and r.version_number>0
