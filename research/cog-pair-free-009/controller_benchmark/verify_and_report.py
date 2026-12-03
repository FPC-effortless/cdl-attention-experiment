"""Reaggregate the completed synthetic-controller CPU timing record."""
import hashlib,json,math,statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
r=json.loads((HERE/'CPU_CONTROLLER_RESULTS.json').read_text())
assert r['status']=='complete' and not r['runtime']['cuda_execution'] and r['optimizer_updates']==0
assert r['checkpoint_sha256']=='28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273'
assert len(r['raw_samples'])==64 and len(r['cells'])==8
for name,digest in r['source_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
keys={(c['batch'],c['mode'],c['method']) for c in r['cells']}
assert len(keys)==8
for c in r['cells']:
 samples=[s for s in r['raw_samples'] if (s['batch'],s['mode'],s['method'])==(c['batch'],c['mode'],c['method'])]
 assert sorted(s['trial'] for s in samples)==list(range(8))
 assert sum(s['warmup'] for s in samples)==3
 for s in samples:
  assert s['method_order'][s['position_within_pair']]==s['method']
  assert s['wall_seconds']==s['elapsed_nanoseconds']/1e9
  assert s['returned_state']['logical_bytes']==8704*s['batch']
  assert s['returned_state']['unique_backing_bytes']>0
 times=[s['wall_seconds'] for s in samples if not s['warmup']]
 assert c['median_wall_seconds']==statistics.median(times)
 assert c['min_wall_seconds']==min(times) and c['max_wall_seconds']==max(times)
 assert c['returned_state']==[s for s in samples if not s['warmup']][0]['returned_state']
for b in (1,16):
 prefills=[s for s in r['raw_samples'] if s['batch']==b and s['mode']=='prefill_512']
 assert len({s['returned_state']['state_sha256'] for s in prefills})==1
 assert len({json.dumps(s['last_logits_sha256'],sort_keys=True) for s in prefills})==1
for c in r['paired_comparisons']:
 original=next(x for x in r['cells'] if x['batch']==c['batch'] and x['mode']==c['mode'] and x['method']=='original')
 adapted=next(x for x in r['cells'] if x['batch']==c['batch'] and x['mode']==c['mode'] and x['method']=='single_event_adapter')
 assert c['original_median_over_adapted_median']==original['median_wall_seconds']/adapted['median_wall_seconds']
 for index,trial in enumerate(range(3,8)):
  samples=[next(s for s in r['raw_samples'] if s['batch']==c['batch'] and s['mode']==c['mode'] and s['method']==method and s['trial']==trial) for method in ('original','single_event_adapter')]
  assert c['paired_speedup_ratios'][index]==samples[0]['wall_seconds']/samples[1]['wall_seconds']
assert r['adapter_dispatch_counts']==[{'single_event_calls':2304,'original_prefill_calls':18}]*2
verification=dict(status='passed',cells=8,recorded_timing_samples=40,warmup_samples=24,all_raw_timings_reaggregated=True,unchanged_prefill_all_recorded_logits_and_state_bitwise_equal=True,source_hashes_rechecked=len(r['source_sha256']),cpu_only=True,scientific_fits=0)
(HERE/'VERIFICATION.json').write_text(json.dumps(verification,indent=2)+'\n')

def get(b,mode,method):return next(c for c in r['cells'] if c['batch']==b and c['mode']==mode and c['method']==method)
def comp(b,mode):return next(c for c in r['paired_comparisons'] if c['batch']==b and c['mode']==mode)
text=f'''# COG009: full-controller CPU decode measurement

The exact one-event delta adapter preserved the trained COG controller's state and decisions on the tested synthetic tensors. In this single CPU run, its median decode latency was **6.58% lower at batch 1** and **7.65% lower at batch 16**. The unchanged-prefill control showed substantial host timing noise, so these measurements are preliminary evidence of a small whole-controller effect, not a reliable production speedup. They do not establish a CUDA controller speedup or improved agent behavior.

## Protocol

- Actual completed006 COG checkpoint, SHA-256 `{r['checkpoint_sha256']}`; {r['parameters']:,} parameters, weights unchanged.
- {r['runtime']['cpu']}; Torch {r['runtime']['torch']}; FP32; one intra-op and one inter-op CPU thread.
- Identical synthetic inputs and cloned identical initial states for both implementations. Each decode trial starts from the reference controller's512-event prefill state and carries state across128 one-event steps.
- Three warmups and five recorded repetitions for each of eight cells. Original/adapter order was randomized within each paired trial; group order was also randomized, using fixed recorded seed90903.
- The measured region includes the whole controller forward and Python decode loop. It excludes input generation, initial-state copying, garbage collection, hash calculation, environment execution, feature construction, external records and serving infrastructure. Garbage collection was disabled within both timed regions.
- Total execution: {r['wall_seconds']:.2f} seconds. No optimizer updates, GPU execution or task-panel observations.

Input hashes, exact initial/final state hashes, source hashes, raw nanosecond timings, trial order and storage measurements are retained in `CPU_CONTROLLER_RESULTS.json`.

## Measured latency

Decode timing is for128 carried one-event steps. Prefill timing is for512 events. Batch16 timings process16 streams together.

| Operation | Batch | Original median, ms | Adapter median, ms | Original / adapter |
|---|---:|---:|---:|---:|
'''
for mode,label in [('decode_128_carried','Decode128'),('prefill_512','Prefill512, unchanged control')]:
 for b in (1,16):
  a=get(b,mode,'original');z=get(b,mode,'single_event_adapter');co=comp(b,mode)
  text+=f'| {label} | {b} | {a["median_wall_seconds"]*1000:.3f} | {z["median_wall_seconds"]*1000:.3f} | {co["original_median_over_adapted_median"]:.3f}× |\n'
text+='''
All five recorded paired decode repetitions favored the adapter at each batch size. However, the unchanged-prefill batch1 control showed an apparent15.9% median improvement despite executing the same mathematical and tensor operations; batch16 was effectively neutral, with one large adapter outlier. This demonstrates noise in the shared host. No causal prefill improvement should be claimed, and the decode effect needs an isolated replication before being treated as robust.

The earlier007 result was a2.6× improvement for an isolated delta operator on a Tesla T4. This009 measurement covers the whole controller on a CPU. Those hardware and scope differences prevent deriving one speedup from the other.

## Numerical and storage checks

Before timing, both implementations had identical weights. Prefill logits and carried state were bitwise identical. Across128 decode steps at batches1 and16, all10,880 categorical choices across the five heads agreed. Maximum absolute logit discrepancy was1.335e-5 and maximum state discrepancy was1.669e-6; both passed the declared atol=rtol=2e-4 checks. These are numerical parity checks on synthetic feature tensors, not task-success measurements.

| Returned state, per stream | Original logical bytes | Adapter logical bytes | Original unique backing bytes | Adapter unique backing bytes |
|---|---:|---:|---:|---:|
'''
for mode,label in [('prefill_512','After512-event prefill'),('decode_128_carried','After carried decode')]:
 a=get(1,mode,'original')['returned_state'];z=get(1,mode,'single_event_adapter')['returned_state']
 text+=f'| {label} | {a["logical_bytes"]:,} | {z["logical_bytes"]:,} | {a["unique_backing_bytes"]:,} | {z["unique_backing_bytes"]:,} |\n'
text+='''
Both implementations retain40KiB of backing storage per stream after prefill despite8.5KiB of logical state, because the existing controller returns views retaining intermediate chunks. After one-event decode, both directly retained states occupy8.5KiB per stream. This adapter does not repair that pre-existing prefill-storage overhead. No CPU peak-memory measurement was attempted.

Independent reaggregation of the recorded JSON verified eight cells,40 timed samples,24 warmups, all medians and pair ratios, source hashes, and bitwise equality of every recorded unchanged-prefill output/state. The adapter's dispatch counters confirm that only one-event calls took the new path;512-event prefills remained on the original operator.

Reproduce: `/tmp/cog003_status_venv/bin/python cog_pair_free_009/controller_benchmark/benchmark_cpu.py`. Verify and rebuild this report: `python cog_pair_free_009/controller_benchmark/verify_and_report.py`. The benchmark uses deterministic tensor fixtures and does not access a held-out task panel.
'''
for a,b in [('controller\'s512','controller\'s 512'),('across128','across 128'),('seed90903','seed 90903'),('for128','for 128'),('for512','for 512'),('Batch16','Batch 16'),('process16','process 16'),('Decode128','Decode 128'),('Prefill512','Prefill 512'),('batch1','batch 1'),('batch16','batch 16'),('apparent15.9','apparent 15.9'),('earlier007','earlier 007'),('a2.6','a 2.6'),('This009','This 009'),('Across128','Across 128'),('batches1 and16','batches 1 and 16'),('all10,880','all 10,880'),('was1.335','was 1.335'),('was1.669','was 1.669'),('After512','After 512'),('retain40KiB','retain 40 KiB'),('despite8.5KiB','despite 8.5 KiB'),('occupy8.5KiB','occupy 8.5 KiB'),('cells,40','cells, 40'),('samples,24','samples, 24'),('path;512','path; 512')]:text=text.replace(a,b)
(HERE/'CPU_CONTROLLER_REPORT.md').write_text(text)
print(json.dumps(verification))
