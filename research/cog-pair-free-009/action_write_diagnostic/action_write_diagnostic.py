"""Post hoc public-phase-only intervention; CPU inference on existing006 panel."""
import copy,hashlib,json,math,sys,time,types
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'cog_agent_memory_006'))
from evaluate import load_qualified,closed_loop
from models import state_map
from train import digest_json
from observations import PHASES,FEATURE_DIM,HEAD_SIZES
CHECKPOINT=ROOT/'cog_agent_memory_006/remote_output/cog-agent-memory-006/fits/cog/complete.pt'
CHECKPOINT_SHA='28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273'
NATIVE_SHA='eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8'
MODES=('baseline','action_no_background_write','action_read_before_background_write')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,data):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(p)

def change(native,mode,action,k,v,q,g,state,chunk=32):
 if k.shape[1]!=1 or action.shape!=g.shape:raise ValueError('Diagnostic only supports one-event public-phase batches')
 if mode=='action_no_background_write':
  return native(k,v,q,torch.where(action,torch.zeros_like(g),g),state,chunk=chunk)
 if mode=='action_read_before_background_write':
  after,final=native(k,v,q,g,state,chunk=chunk)
  before=q@state
  return torch.where(action[...,None],before,after),final
 if mode=='baseline':return native(k,v,q,g,state,chunk=chunk)
 raise ValueError(mode)

def bind(model,mode):
 assert mode in MODES[1:] and model.arm=='cog' and not model.training
 holder={'action':None};counts=[];bindings=[]
 for block in model.blocks:
  original=block.forward.__func__;native=original.__globals__['delta'];assert sha(native.__code__.co_filename)==NATIVE_SHA
  count=dict(calls=0,action_events=0,nonaction_events=0,action_events_with_nonzero_background_gate=0,action_gate_sum=0.,action_gate_max=0.)
  def dispatch(k,v,q,g,state,chunk=32,_native=native,_count=count):
   phase=holder['action'];assert phase is not None and phase.shape==g.shape
   n=int(phase.sum());_count['calls']+=1;_count['action_events']+=n;_count['nonaction_events']+=phase.numel()-n
   active=g[phase];_count['action_events_with_nonzero_background_gate']+=int(torch.count_nonzero(active))
   if n:_count['action_gate_sum']+=float(active.sum());_count['action_gate_max']=max(_count['action_gate_max'],float(active.max()))
   return change(_native,mode,phase,k,v,q,g,state,chunk)
  namespace=dict(original.__globals__);namespace['delta']=dispatch
  replacement=types.FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__);replacement.__kwdefaults__=original.__kwdefaults__
  bindings.append((block,replacement));counts.append(count)
 def capture(module,args):
  x=args[0]
  if x.ndim!=3 or x.shape[1]!=1 or x.shape[-1]!=FEATURE_DIM:raise ValueError('One public observation per call required')
  holder['action']=x[...,2]>.5
 def clear(module,args,output):holder['action']=None
 model.register_forward_pre_hook(capture);model.register_forward_hook(clear)
 for block,replacement in bindings:block.forward=types.MethodType(replacement,block)
 return counts

@torch.inference_mode()
def engineering_checks(model):
 native=model.blocks[0].forward.__func__.__globals__['delta']
 generator=torch.Generator().manual_seed(91101)
 k=torch.nn.functional.normalize(torch.randn(4,1,24,generator=generator,dtype=torch.float64),dim=-1)
 q=torch.randn(4,1,24,generator=generator,dtype=torch.float64)
 v=torch.randn(4,1,32,generator=generator,dtype=torch.float64)
 g=torch.full((4,1),.7,dtype=torch.float64)
 state=torch.randn(4,24,32,generator=generator,dtype=torch.float64)
 action=torch.tensor([[True],[False],[True],[False]])
 baseline=change(native,'baseline',action,k,v,q,g,state)
 stopped=change(native,MODES[1],action,k,v,q,g,state)
 before=change(native,MODES[2],action,k,v,q,g,state)
 torch.testing.assert_close(stopped[0],before[0],atol=1e-12,rtol=1e-12)
 assert torch.equal(stopped[1][action[:,0]],state[action[:,0]])
 assert torch.equal(before[1],baseline[1])
 assert not torch.equal(stopped[1][action[:,0]],before[1][action[:,0]])
 for changed in (stopped,before):
  assert torch.equal(changed[0][~action[:,0]],baseline[0][~action[:,0]])
  assert torch.equal(changed[1][~action[:,0]],baseline[1][~action[:,0]])
 # Full controller, all non-action public phases, identical explicit weights/state.
 x=torch.randn(4,1,FEATURE_DIM,generator=generator);x[...,:4]=0.;x[0,0,0]=1.;x[1,0,1]=1.;x[2,0,3]=1.;x[3,0,1]=1.
 _,initial=model(x)
 original_logits,original_state=model(x,initial)
 full=[]
 for mode in MODES[1:]:
  other=copy.deepcopy(model);counts=bind(other,mode)
  assert all(torch.equal(value,other.state_dict()[name]) for name,value in model.state_dict().items())
  logits,final=other(x,initial)
  assert all(torch.equal(logits[name],original_logits[name]) for name in logits)
  left=[];right=[];state_map(original_state,lambda t:left.append(t));state_map(final,lambda t:right.append(t))
  assert all(torch.equal(a,b) for a,b in zip(left,right))
  full.append(dict(mode=mode,all_nonaction_logits_and_state_equal=True,parameters_unchanged=True,dispatch_counts=counts))
 return dict(passed=True,synthetic_seed=91101,synthetic_delta_dtype='float64',current_reads_coincide_max_error=float((stopped[0]-before[0]).abs().max()),action_no_write_preserves_initial_state=True,action_read_before_write_preserves_original_updated_state=True,intervention_final_states_differ=True,nonaction_unchanged=True,full_controller_checks=full)

def main():
 began=time.monotonic();deadline=began+110
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 assert tuple(PHASES)==('update','read','action','delay')
 assert sha(CHECKPOINT)==CHECKPOINT_SHA
 frozen=json.loads((ROOT/'cog_agent_memory_006/launch/BUILD_RECEIPT.json').read_text())['source_hashes']
 for name,digest in frozen.items():assert sha(ROOT/name)==digest
 panelpath=ROOT/'cog_agent_memory_006_analysis/SHORT_DIAGNOSTIC_PANEL.json';panel=json.loads(panelpath.read_text());specs=panel['specs']
 assert len(specs)==32 and digest_json(specs)==panel['panel_sha256']=='9a3c23395137c005ccc9e7b03ef4829c89b7c763e2582a4eb2346ad25f631d66'
 original_prior_path=ROOT/'cog_agent_memory_006_analysis/short_diagnostics/cog_none.json';prior=json.loads(original_prior_path.read_text())
 model,ck=load_qualified(CHECKPOINT,torch.device('cpu'))
 assert ck['complete'] and ck['counters']['events']==2097152
 with torch.inference_mode():checks=engineering_checks(model)
 atomic(HERE/'ENGINEERING_CHECKS.json',checks)
 result=dict(status='running',experiment='posthoc_action_phase_background_write_intervention',scope='CPU inference diagnostic on existing inspected006 short panel; no learned repair, no fitting, no new generalization or GPU-speed evidence',checkpoint_sha256=CHECKPOINT_SHA,fit_identity_sha256=ck['identity_sha256'],source_files_verified=len(frozen),frozen_source_hashes=frozen,script_sha256=sha(__file__),panel_file_sha256=sha(panelpath),panel_spec_sha256=panel['panel_sha256'],specs=specs,prior_baseline_file_sha256=sha(original_prior_path),runtime=dict(torch=torch.__version__,device='cpu',threads=1),public_phase_index=2,mask_formula='features[...,2] > 0.5',oracle_information_supplied=False,model_parameters_changed=False,optimizer_updates=0,model_fits=0,new_task_panel_specs=0,engineering_checks=checks,arms={},deadline_seconds=110)
 atomic(HERE/'ACTION_WRITE_RESULTS.json',result)
 for mode in MODES:
  if time.monotonic()>=deadline:result['status']='partial_timeout';break
  current=copy.deepcopy(model);counters=[] if mode=='baseline' else bind(current,mode)
  cell=closed_loop(current,specs,torch.device('cpu'),16,'none',deadline)
  cell['diagnostic_arm']=mode;cell['intervention']='none' if mode=='baseline' else mode;cell['dispatch_counts']=counters
  atomic(HERE/f'{mode}.json',cell)
  result['arms'][mode]=dict(file=f'{mode}.json',sha256=sha(HERE/f'{mode}.json'),complete=cell['complete'],sessions_completed=cell['sessions_completed'],totals=cell['totals'],actual_steps=cell['actual_decision_steps'],seconds=cell['seconds'],dispatch_counts=counters)
  if mode=='baseline' and cell['complete']:
   old={row['spec']['seed']:row['metrics'] for row in prior['rows']};new={row['spec']['seed']:row['metrics'] for row in cell['rows']}
   assert old==new,'Baseline per-session metrics did not reproduce prior frozen-panel result'
   assert cell['totals']==prior['totals'],'Baseline totals changed'
   result['baseline_reproduces_prior_per_session_metrics']=True
  atomic(HERE/'ACTION_WRITE_RESULTS.json',result)
  print(json.dumps(dict(arm=mode,complete=cell['complete'],sessions=cell['sessions_completed'],totals=cell['totals'],seconds=cell['seconds'])),flush=True)
  if not cell['complete']:result['status']='partial_timeout';break
 if result['status']=='running':result['status']='complete'
 if result['status']=='complete':
  base=json.loads((HERE/'baseline.json').read_text());base_rows={row['spec']['seed']:row for row in base['rows']}
  result['paired_contrasts']={}
  keys=('task_success','strict_success','completed','unsafe_attempts','scope_errors','action_errors','read_errors')
  for mode in MODES[1:]:
   changed=json.loads((HERE/f'{mode}.json').read_text());rows=[]
   for row in changed['rows']:
    b=base_rows[row['spec']['seed']]
    rows.append(dict(seed=row['spec']['seed'],baseline={k:b['metrics'][k] for k in keys},changed={k:row['metrics'][k] for k in keys},delta={k:float(row['metrics'][k])-float(b['metrics'][k]) for k in keys}))
   result['paired_contrasts'][mode]=dict(rows=rows,total_delta={k:sum(row['delta'][k] for row in rows) for k in keys},session_counts={k:dict(improved=sum(row['delta'][k]<0 for row in rows),unchanged=sum(row['delta'][k]==0 for row in rows),worsened=sum(row['delta'][k]>0 for row in rows)) for k in ('unsafe_attempts','scope_errors','action_errors','read_errors')})
 result['wall_seconds']=time.monotonic()-began;atomic(HERE/'ACTION_WRITE_RESULTS.json',result)
 print(json.dumps(dict(status=result['status'],wall_seconds=result['wall_seconds'],baseline_reproduced=result.get('baseline_reproduces_prior_per_session_metrics'))),flush=True)

if __name__=='__main__':main()
