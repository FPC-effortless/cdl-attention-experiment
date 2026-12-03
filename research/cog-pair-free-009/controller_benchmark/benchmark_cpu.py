"""Paired CPU controller timing on synthetic tensors; no fitting or task panel."""
import copy,gc,hashlib,json,math,platform,random,statistics,sys,time
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'cog_agent_memory_006'))
from models import build_model,state_map
from observations import FEATURE_DIM,HEAD_SIZES
from cog_pair_free_009.decode_adapter import bind_single_event_decode
CHECKPOINT=ROOT/'cog_agent_memory_006/remote_output/cog-agent-memory-006/fits/cog/complete.pt'
EXPECTED='28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273'
METHODS=('original','single_event_adapter')
WARMUPS,REPEATS=3,5

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def tensor_sha(t):
 t=t.detach().cpu().contiguous()
 h=hashlib.sha256();h.update(json.dumps(dict(dtype=str(t.dtype),shape=list(t.shape)),sort_keys=True).encode());h.update(t.numpy().tobytes());return h.hexdigest()
def state_parts(state):
 leaves=[];state_map(state,lambda x:leaves.append(x));return leaves

def state_record(state):
 leaves=state_parts(state);storages={}
 for t in leaves:
  s=t.untyped_storage();storages[s.data_ptr()]=s.nbytes()
 rows=[dict(shape=list(t.shape),dtype=str(t.dtype),sha256=tensor_sha(t),logical_bytes=t.numel()*t.element_size(),backing_bytes=t.untyped_storage().nbytes()) for t in leaves]
 return dict(leaves=rows,state_sha256=hashlib.sha256(json.dumps([x['sha256'] for x in rows],separators=(',',':')).encode()).hexdigest(),logical_bytes=sum(x['logical_bytes'] for x in rows),unique_backing_bytes=sum(storages.values()))

def clone_state(state):return state_map(state,lambda x:x.clone())
def logits_record(logits):return {name:tensor_sha(value) for name,value in logits.items()}
def atomic(path,value):
 p=Path(path);temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(p)

def main():
 started=time.monotonic();deadline=started+110
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 assert digest(CHECKPOINT)==EXPECTED
 checkpoint=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
 original=build_model('cog',FEATURE_DIM,HEAD_SIZES,60601,256).eval()
 original.load_state_dict(checkpoint['model'],strict=True)
 adapted=copy.deepcopy(original);counters=bind_single_event_decode(adapted)
 models=dict(original=original,single_event_adapter=adapted)
 for name,value in original.state_dict().items():assert torch.equal(value,adapted.state_dict()[name])
 cpu='unknown'
 for line in Path('/proc/cpuinfo').read_text().splitlines():
  if line.startswith('model name'):cpu=line.split(':',1)[1].strip();break
 result=dict(status='running',scope='full trained EventCOG controller on synthetic feature tensors; excludes environment, feature construction, record store, networking and serving scheduler',checkpoint_sha256=EXPECTED,parameters=sum(p.numel() for p in original.parameters()),dtype='float32',runtime=dict(torch=torch.__version__,python=platform.python_version(),cpu=cpu,threads=1,interop_threads=1,cuda_execution=False),warmups=WARMUPS,repeats=REPEATS,batches=[1,16],prefill_length=512,decode_steps=128,randomized_method_order_seed=90903,fixture_seeds={str(b):90900+b for b in (1,16)},fixtures={},parity=[],raw_samples=[],cells=[],scientific_model_fits=0,optimizer_updates=0,task_panel_observations_generated=0,task_capability_evaluation=False,source_sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'cog_pair_free_009/decode_adapter.py',ROOT/'cog_pair_free_007/pair_free_delta.py',ROOT/'cog_agent_memory_006/models.py',ROOT/'cog_agent_memory_006/observations.py',ROOT/'recovered/evidence/cog040_native_sparse_impl/reference/cog040_lr_bridge/model.py']})
 fixtures={}
 with torch.inference_mode():
  for batch in (1,16):
   gen=torch.Generator().manual_seed(90900+batch)
   prefill=torch.randn(batch,512,FEATURE_DIM,generator=gen,dtype=torch.float32)
   events=torch.randn(batch,128,FEATURE_DIM,generator=gen,dtype=torch.float32)
   y0,s0=original(prefill);y1,s1=adapted(prefill)
   assert all(torch.equal(y0[n],y1[n]) for n in y0)
   assert all(torch.equal(a,b) for a,b in zip(state_parts(s0),state_parts(s1)))
   initial=clone_state(s0);state0=clone_state(initial);state1=clone_state(initial)
   err_logits=err_state=0.;choices=0
   for t in range(128):
    left,state0=original(events[:,t:t+1],state0);right,state1=adapted(events[:,t:t+1],state1)
    for name in left:
     torch.testing.assert_close(left[name],right[name],atol=2e-4,rtol=2e-4)
     assert torch.equal(left[name].argmax(-1),right[name].argmax(-1))
     choices+=left[name].shape[0]
     err_logits=max(err_logits,float((left[name]-right[name]).abs().max()))
    for a,b in zip(state_parts(state0),state_parts(state1)):
     torch.testing.assert_close(a,b,atol=2e-4,rtol=2e-4);err_state=max(err_state,float((a-b).abs().max()))
   fixtures[batch]=(prefill,events,initial)
   result['fixtures'][str(batch)]=dict(prefill_tensor_sha256=tensor_sha(prefill),decode_tensor_sha256=tensor_sha(events),decode_initial_state=state_record(initial),prefill_returned_state=state_record(s0),reference_decode_final_state=state_record(state0),adapted_decode_final_state=state_record(state1),reference_last_logits_sha256=logits_record(left),adapted_last_logits_sha256=logits_record(right))
   result['parity'].append(dict(batch=batch,prefill_bitwise_equal=True,decode_steps=128,max_logit_absolute_error=err_logits,max_state_absolute_error=err_state,all_head_choices_equal=True,head_choices_checked=choices,atol=2e-4,rtol=2e-4))
  assert counters==[{'single_event_calls':256,'original_prefill_calls':2}]*2
  order_rng=random.Random(90903)
  groups=[(b,mode) for b in (1,16) for mode in ('prefill_512','decode_128_carried')]
  order_rng.shuffle(groups)
  result['group_order']=[dict(batch=b,mode=mode) for b,mode in groups]
  for batch,mode in groups:
   prefill,events,initial=fixtures[batch]
   for trial in range(WARMUPS+REPEATS):
    method_order=list(METHODS);order_rng.shuffle(method_order)
    for position,method in enumerate(method_order):
     if time.monotonic()>=deadline:raise RuntimeError('Engineering benchmark110-second budget exhausted')
     model=models[method];state=clone_state(initial) if mode=='decode_128_carried' else None
     gc.collect();enabled=gc.isenabled();gc.disable()
     try:
      begin=time.perf_counter_ns()
      if mode=='prefill_512':logits,state=model(prefill)
      else:
       for t in range(128):logits,state=model(events[:,t:t+1],state)
      elapsed_ns=time.perf_counter_ns()-begin
     finally:
      if enabled:gc.enable()
     sample=dict(batch=batch,mode=mode,method=method,trial=trial,warmup=trial<WARMUPS,position_within_pair=position,method_order=method_order,elapsed_nanoseconds=elapsed_ns,wall_seconds=elapsed_ns/1e9,returned_state=state_record(state),last_logits_sha256=logits_record(logits))
     result['raw_samples'].append(sample)
     del logits,state
   atomic(HERE/'CPU_CONTROLLER_RESULTS.json',result)
 for batch,mode in groups:
  for method in METHODS:
   samples=[s for s in result['raw_samples'] if s['batch']==batch and s['mode']==mode and s['method']==method and not s['warmup']]
   assert len(samples)==5
   times=[s['wall_seconds'] for s in samples]
   assert len({s['returned_state']['state_sha256'] for s in samples})==1
   row=dict(batch=batch,mode=mode,method=method,samples=5,median_wall_seconds=statistics.median(times),min_wall_seconds=min(times),max_wall_seconds=max(times),mean_wall_seconds=statistics.mean(times),stdev_wall_seconds=statistics.stdev(times),returned_state=samples[0]['returned_state'])
   if mode=='decode_128_carried':row['median_microseconds_per_batch_step']=row['median_wall_seconds']*1e6/128
   result['cells'].append(row)
 result['paired_comparisons']=[]
 for batch,mode in groups:
  pair=[next(c for c in result['cells'] if c['batch']==batch and c['mode']==mode and c['method']==method) for method in METHODS]
  ratio=pair[0]['median_wall_seconds']/pair[1]['median_wall_seconds']
  pairs=[]
  for trial in range(WARMUPS,WARMUPS+REPEATS):
   sample=[next(s for s in result['raw_samples'] if s['batch']==batch and s['mode']==mode and s['method']==method and s['trial']==trial) for method in METHODS]
   pairs.append(sample[0]['wall_seconds']/sample[1]['wall_seconds'])
  result['paired_comparisons'].append(dict(batch=batch,mode=mode,original_median_over_adapted_median=ratio,adapter_latency_change_percent=(1/ratio-1)*100,paired_speedup_ratios=pairs,median_paired_speedup=statistics.median(pairs)))
 result['status']='complete';result['wall_seconds']=time.monotonic()-started;result['adapter_dispatch_counts']=counters
 result['timing_scope']='includes full controller forward and Python one-event loop; excludes input generation, initial-state cloning, garbage collection, state hashing, environment and record backend; GC disabled inside both timed methods'
 atomic(HERE/'CPU_CONTROLLER_RESULTS.json',result)
 print(json.dumps({k:result[k] for k in ('status','wall_seconds','runtime','parity','paired_comparisons')},indent=2))

if __name__=='__main__':main()
