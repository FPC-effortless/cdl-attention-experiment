"""Independently verify completed provider artifacts and reaggregate raw cells."""
import hashlib,json,math,statistics,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
STUDY=ROOT/'cog_pair_free_007'
PROVIDER=STUDY/'remote_output/cog-pair-free-007'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())
def close(a,b):assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-15),(a,b)
manifest=read(PROVIDER/'OUTPUT_SHA256.json')
for name,digest in manifest.items():
 path=PROVIDER/name
 assert path.resolve().is_relative_to(PROVIDER.resolve()),name
 assert path.is_file(),f'Missing provider artifact: {name}'
 assert sha(path)==digest,f'Hash mismatch: {name}'
source_hashes=read(PROVIDER/'SOURCE_SHA256.json')
expected_source=read(STUDY/'review_20261203/VERIFICATION.json')['payload_files']
assert source_hashes==expected_source
with zipfile.ZipFile(PROVIDER/'executed_source.zip') as archive:
 assert sorted(archive.namelist())==sorted(expected_source)
 for name,digest in expected_source.items():assert hashlib.sha256(archive.read(name)).hexdigest()==digest
r=read(PROVIDER/'measurements/RESULTS.json');m=read(PROVIDER/'measurements/MANIFEST.json');parity=read(PROVIDER/'measurements/PARITY.json')
assert m==r['manifest'] and parity==r['parity']
assert r['complete'] is True and r['phase']=='complete' and m['expected_cells']==40
assert parity['passed'] is True and len(parity['cases'])==8
assert m['runtime']['device_name']=='Tesla T4' and m['training_optimizer_steps']==0 and m['model_fits']==0
assert m['keys']==24 and m['values']==32 and m['dtype']=='float32' and m['batches']==[1,16] and m['prefill_lengths']==[128,512]
assert m['warmups']==3 and m['repeats']==5 and m['decode_steps']==128
expected={(method,b,t,mode) for method in m['methods'] for b in (1,16) for t in (128,512) for mode in ('inference_prefill','forward_backward')}
expected|={(method,b,1,'decode_128_carried_steps') for method in m['methods'] for b in (1,16)}
keys=[(c['method'],c['batch'],c['length'],c['mode']) for c in r['cells']]
assert len(keys)==40 and len(set(keys))==40 and set(keys)==expected
cell_files=list((PROVIDER/'measurements').glob('cell_*.json'));assert len(cell_files)==40
by_key={k:c for k,c in zip(keys,r['cells'])}
for path in cell_files:
 c=read(path);key=(c['method'],c['batch'],c['length'],c['mode']);assert c==by_key[key]
summaries=[]
for c in r['cells']:
 assert c['status']=='complete' and c['warmups']==3 and c['repeats']==5 and len(c['samples'])==5
 samples=c['samples'];wall=[s['wall_seconds'] for s in samples];cuda=[s['cuda_elapsed_ms'] for s in samples]
 assert all(math.isfinite(v) and v>0 for v in wall+cuda)
 close(c['median_wall_seconds'],statistics.median(wall));close(c['median_cuda_elapsed_ms'],statistics.median(cuda))
 assert c['max_peak_allocated_cuda_bytes']==max(s['peak_allocated_cuda_bytes'] for s in samples)
 assert c['max_peak_increment_bytes']==max(s['peak_increment_bytes'] for s in samples)
 assert c['persistent_logical_state_bytes']==c['batch']*24*32*4
 assert c['max_returned_state_backing_storage_bytes']==max(s['returned_state_backing_storage_bytes'] for s in samples)
 for s in samples:
  assert s['peak_increment_bytes']==s['peak_allocated_cuda_bytes']-s['allocated_baseline_bytes']>=0
  assert s['returned_state_logical_bytes']==c['persistent_logical_state_bytes']
  assert s['returned_state_backing_storage_bytes']>=s['returned_state_logical_bytes']
 indexed=c['method']=='indexed_fixed_route_scan'
 assert c['supplied_integer_routes']==indexed
 assert c['mathematical_scope']==('onehot_specialization' if indexed else 'same_dense_recurrence')
 if c['mode']=='decode_128_carried_steps':
  assert c['steps_per_repeat']==128
  close(c['mean_batch_step_seconds_at_median'],statistics.median(wall)/128)
  close(c['events_per_second_at_median'],c['batch']*128/statistics.median(wall))
 else:
  assert c['retained_outputs_bytes']==c['batch']*c['length']*32*4
  assert c['gradient_inputs']==(['beta','v','initial'] if indexed else ['k','v','q','beta','initial'])
 row={key:c[key] for key in ('method','batch','length','mode','supplied_integer_routes','mathematical_scope','median_wall_seconds','median_cuda_elapsed_ms','max_peak_allocated_cuda_bytes','max_peak_increment_bytes','persistent_logical_state_bytes','max_returned_state_backing_storage_bytes')}
 row.update(wall_min_seconds=min(wall),wall_max_seconds=max(wall),sample_count=5,state_backing_to_logical_ratio=c['max_returned_state_backing_storage_bytes']/c['persistent_logical_state_bytes'])
 if c['mode']=='decode_128_carried_steps':row['median_wall_batch_step_microseconds']=statistics.median(wall)*1e6/128
 summaries.append(row)
ratio_rows=[]
for c in summaries:
 reference=by_key[('native_chunk32',c['batch'],c['length'],c['mode'])]
 ratio_rows.append(dict(method=c['method'],batch=c['batch'],length=c['length'],mode=c['mode'],wall_time_over_native=c['median_wall_seconds']/reference['median_wall_seconds'],speedup_vs_native=reference['median_wall_seconds']/c['median_wall_seconds'],peak_increment_over_native=c['max_peak_increment_bytes']/reference['max_peak_increment_bytes']))
status=read(PROVIDER/'status.json');receipt=read(STUDY/'launch/LAUNCH_RECEIPT.json')
assert status['phase']=='measurement_process_returned' and status['source_payload_sha256']=='7d0eeb604352c3cbf8fb5f15330f87d110957af74f3fe851dc35d2239e66b515'
max_output=max(x['output']['max_abs'] for x in parity['cases']);max_state=max(x['state']['max_abs'] for x in parity['cases']);max_grad=max(g['max_abs'] for x in parity['cases'] for g in x.get('gradients',{}).values())
result=dict(status='completed_independently_verified',scope='isolated GPU operators; no model fitting or agent-task capability measurement',provider=dict(kernel_ref=receipt['kernel_ref'],kernel_id=receipt['kernel_id'],version_number=receipt['version_number'],url=receipt['url']),runtime=m['runtime'],source_payload_sha256=status['source_payload_sha256'],output_index_sha256=sha(PROVIDER/'OUTPUT_SHA256.json'),provider_files_verified=len(manifest),source_files_verified=len(source_hashes),measurement_wall_seconds=r['elapsed_seconds'],driver_wall_seconds=status['wall_seconds'],cells_verified=40,raw_timing_samples_verified=200,parity=dict(passed=True,cases=8,max_output_absolute_error=max_output,max_state_absolute_error=max_state,max_gradient_absolute_error=max_grad,elementwise_assertion_atol=parity['atol'],elementwise_assertion_rtol=parity['rtol']),cells=summaries,relative_to_native=ratio_rows,optimizer_updates=0,model_fits=0,qualifications=['Indexed has supplied routes, a different one-hot structural function and only three continuous gradient inputs.','Projection and route-learning costs excluded.','Indexed prefill includes host-synchronizing validation and sorting; comparisons describe these implementations.','Method order fixed, three warmups and five samples per cell.','Peak increment subtracts live baseline, including fixtures and any previously initialized persistent CUDA workspace; not total serving memory.','Direct state backing measurement excludes autograd graph.'])
(HERE/'GPU_VERIFIED_SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ('status','provider_files_verified','source_files_verified','cells_verified','raw_timing_samples_verified','parity','measurement_wall_seconds','driver_wall_seconds')},indent=2))
