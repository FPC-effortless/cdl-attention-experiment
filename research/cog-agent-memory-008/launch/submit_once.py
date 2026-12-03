"""Submit the frozen private008 study once, after explicit transfer approval."""
import argparse
import hashlib
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REF = 'eweewee2/cog-agent-memory-008-loss-repair'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def atomic(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)

parser = argparse.ArgumentParser()
parser.add_argument('--submit', action='store_true')
args = parser.parse_args()
build = json.loads((HERE/'BUILD_RECEIPT.json').read_text())
assert sha(HERE/'run.py') == build['run_sha256']
assert sha(HERE/'kernel-metadata.json') == build['metadata_sha256']
for name, digest in build['source_files'].items():
    assert sha(ROOT/name) == digest, name
if not args.submit:
    print(json.dumps(dict(verified=True, submitted=False,
                         run_sha256=build['run_sha256'])))
    raise SystemExit()
approval = json.loads((HERE/'EXPLICIT_APPROVAL.json').read_text())
assert approval['approved'] is True and approval['kernel_ref'] == REF
assert approval['run_sha256'] == build['run_sha256']
assert approval['provider_timeout_seconds'] == 5400
assert approval['conservative_max_gpu_seconds'] == 10800
assert not (HERE/'SUBMISSION_ATTEMPT.json').exists(), 'Inspect existing attempt before any retry'
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()
found = api.kernels_list(mine=True, search='cog-agent-memory-008-loss-repair', page_size=100) or []
assert not any(x is not None and x.ref == REF for x in found), 'Slug already exists'
original_status = str(api.kernels_status('eweewee2/cog-agent-memory-006-60601/1').status)
assert original_status.endswith('.COMPLETE'), 'Mounted006 source must be complete'
operator_status = str(api.kernels_status('eweewee2/cog-pair-free-007-operator/1').status)
assert operator_status.endswith('.COMPLETE'), 'Avoid overlap with this workstream operator job'
quota = api.quota_view().gpu_quota
remaining = (quota.total_time_allowed - quota.time_used - quota.time_reserved).total_seconds()
receipt = dict(observed_unix=time.time(), remaining_gpu_seconds=remaining,
               paid_scaling=quota.is_pay_to_scale_enabled,
               original006_status=original_status, operator007_status=operator_status,
               conservative_max_gpu_seconds=10800)
atomic(HERE/'PRE_SUBMIT_QUOTA.json', receipt)
assert not quota.is_pay_to_scale_enabled and remaining >= 10800, 'Insufficient free quota or paid scaling enabled'
attempt = dict(phase='attempt_before_response', kernel_ref=REF, attempt_unix=time.time(),
               run_sha256=build['run_sha256'], payload_sha256=build['payload_sha256'],
               provider_timeout_seconds=5400, conservative_max_gpu_seconds=10800)
with (HERE/'SUBMISSION_ATTEMPT.json').open('x') as handle:
    handle.write(json.dumps(attempt, indent=2)+'\n')
try:
    response = api.kernels_push(str(HERE), timeout='5400', acc='NvidiaTeslaT4', no_run=False)
except BaseException as error:
    atomic(HERE/'SUBMISSION_UNCERTAIN.json', dict(attempt, error_type=type(error).__name__,
           instruction='Inspect provider state; never automatically retry'))
    raise
receipt = dict(attempt, phase='response_received', response_unix=time.time(),
               ref=response.ref, url=response.url, version_number=response.version_number,
               kernel_id=response.kernel_id, error=response.error,
               invalid_kernel_sources=response.invalid_kernel_sources)
atomic(HERE/'LAUNCH_RECEIPT.json', receipt)
print(json.dumps(receipt, indent=2))
assert not response.error and response.kernel_id > 0 and response.version_number > 0
