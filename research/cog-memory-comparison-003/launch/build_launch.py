"""Freeze the reviewed local source into a Kaggle script; never submit a job."""
from pathlib import Path
import base64,gzip,hashlib,json

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[1]
def main():
 reviewed=json.loads((WORKSPACE/'cog040_memory_compare_003/restart_checks.json').read_text())
 assert reviewed['passed'] is True
 for name,digest in reviewed['source_hashes'].items():
  path=(WORKSPACE/'cog040_native_sparse_impl/checkpoint_adapter.py') if name=='reference/checkpoint_adapter.py' else WORKSPACE/'cog040_memory_compare_003'/name
  if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError(f'reviewed source changed: {name}')
 names=[f'cog040_memory_compare_003/{name}' for name in ['train.py','model.py','comparison.py','multiread.py','gpu_preflight.py','final_evaluate.py']]
 names += ['cog040_native_sparse_impl/checkpoint_adapter.py','cog040_native_sparse_impl/grouped_ffn.py']
 names += [str(p.relative_to(WORKSPACE)) for p in sorted((WORKSPACE/'cog040_native_sparse_impl/reference').rglob('*.py'))]
 names += ['cog040_memory_compare_003/training_recovery/source/packer/pack.py',
  'cog040_memory_compare_003/training_recovery/source/cog_tinystories_scratch_001/DATA.json',
  'cog040_memory_compare_003/training_recovery/source/cog_tinystories_next/RESERVED_STORY_IDS.json']
 payload={name:(WORKSPACE/name).read_text() for name in names}
 raw=gzip.compress(json.dumps(payload,sort_keys=True).encode(),mtime=0)
 digest=hashlib.sha256(raw).hexdigest()
 script=(HERE/'driver_template.py').read_text().replace('__PAYLOAD_BASE64__',base64.b64encode(raw).decode()).replace('__PAYLOAD_SHA256__',digest)
 compile(script,str(HERE/'run.py'),'exec')
 (HERE/'run.py').write_text(script)
 source_hashes={name:hashlib.sha256(contents.encode()).hexdigest() for name,contents in payload.items()}
 receipt={'status':'prepared_not_submitted','payload_sha256':digest,'source_hashes':source_hashes,
  'run_sha256':hashlib.sha256(script.encode()).hexdigest(),'source_files':len(names),
  'reviewed_restart_checks_sha256':hashlib.sha256((WORKSPACE/'cog040_memory_compare_003/restart_checks.json').read_bytes()).hexdigest(),
  'metadata_sha256':hashlib.sha256((HERE/'kernel-metadata.json').read_bytes()).hexdigest(),
  'provider_timeout_seconds':16200,'requested_accelerator_shape':'NvidiaTeslaT4',
  'kernel_ref':'eweewee2/cog-native-memory-compare-003-9401'}
 prior=HERE/'BUILD_RECEIPT.json'
 if prior.exists():
  previous=json.loads(prior.read_text())
  if previous['run_sha256']!=receipt['run_sha256']:
   previous['status']='superseded_unsubmitted_draft'
   (HERE/'SUPERSEDED_BUILD_RECEIPT.json').write_text(json.dumps(previous,indent=2)+'\n')
   receipt['supersedes_unsubmitted_run_sha256']=previous['run_sha256']
 if (HERE/'APPROVAL_BLOCK.json').exists():
  receipt['execution_status']='blocked_pending_explicit_user_approval'
  receipt['approval_block_receipt']='APPROVAL_BLOCK.json'
 (HERE/'BUILD_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
