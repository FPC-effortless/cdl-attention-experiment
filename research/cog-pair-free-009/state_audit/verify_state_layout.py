"""Read-only audit of trained COG state padding and recurrent retention.

Pack/unpack here demonstrates lossless checkpoint/transport layout only. The
frozen controller still consumes and returns the original layout.
"""
import hashlib,json,math,sys
from pathlib import Path
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'cog_agent_memory_006'))
from models import build_model,state_map
from observations import FEATURE_DIM,HEAD_SIZES
from cog_pair_free_009.compact_state import state_storage
CHECKPOINT=ROOT/'cog_agent_memory_006/remote_output/cog-agent-memory-006/fits/cog/complete.pt'
EXPECTED='28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273'

def leaves(state):
 xs=[];state_map(state,lambda x:xs.append(x));return xs

def digest_tensor(x):
 t=x.detach().cpu().contiguous();h=hashlib.sha256();h.update(json.dumps([str(t.dtype),list(t.shape)]).encode());h.update(t.numpy().tobytes());return h.hexdigest()

def state_digest(state):return hashlib.sha256(json.dumps([digest_tensor(x) for x in leaves(state)]).encode()).hexdigest()

def pack(state):
 if len(state)!=2:raise ValueError('Expected two qualified layers')
 out=[]
 for recurrent,memory in state:
  if recurrent.ndim!=2 or recurrent.shape[-1]!=64 or memory.shape!=(recurrent.shape[0],32,32):raise ValueError('Unexpected state layout')
  if torch.count_nonzero(memory[:,:8,8:]).item()!=0:raise ValueError('Refuse to discard nonzero padding')
  out.append((recurrent.clone(),memory[:,:8,:8].clone(),memory[:,8:,:].clone()))
 return out

def unpack(packed):
 return [(recurrent.clone(),torch.cat((F.pad(direct,(0,24)),background),dim=1)) for recurrent,direct,background in packed]

def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()==EXPECTED
 ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
 model=build_model('cog',FEATURE_DIM,HEAD_SIZES,60601,256).eval();model.load_state_dict(ck['model'],strict=True)
 gate_records=[];handles=[]
 for index,block in enumerate(model.blocks):
  def hook(module,args,output,index=index):
   raw=output.chunk(2,-1)[1]
   gate=.5+.49*raw.sigmoid()
   paired=gate.unflatten(-1,(32,2)).mean(-1,keepdim=True).expand(*gate.shape[:-1],32,2).flatten(-2)
   gate_records.append(dict(layer=index,min=float(paired.min()),max=float(paired.max()),shape=list(paired.shape)))
  handles.append(block.inp.register_forward_hook(hook))
 records=[];continuations=[]
 with torch.inference_mode():
  for batch in (1,16):
   for length in (1,33,512):
    seed=91000+1000*batch+length
    x=torch.randn(batch,length,FEATURE_DIM,generator=torch.Generator().manual_seed(seed))
    logits,state=model(x)
    padding=[memory[:,:8,8:] for recurrent,memory in state]
    assert all(torch.count_nonzero(x).item()==0 for x in padding)
    packed=pack(state);roundtrip=unpack(packed)
    assert all(torch.equal(a,b) for a,b in zip(leaves(state),leaves(roundtrip)))
    before=state_storage(state);middle=state_storage(packed);after=state_storage(roundtrip)
    assert before['logical_bytes']==8704*batch
    assert middle['logical_bytes']==middle['unique_backing_bytes']==7168*batch
    assert after['logical_bytes']==after['unique_backing_bytes']==8704*batch
    records.append(dict(batch=batch,length=length,seed=seed,input_sha256=digest_tensor(x),padding_elements_per_layer=192*batch,padding_nonzero_per_layer=[int(torch.count_nonzero(p)) for p in padding],original=before,packed=middle,unpacked=after,state_roundtrip_bitwise_equal=True,state_sha256=state_digest(state),roundtrip_state_sha256=state_digest(roundtrip)))
    for following in (1,17):
     future=torch.randn(batch,following,FEATURE_DIM,generator=torch.Generator().manual_seed(seed+following+100000))
     left,end0=model(future,state);right,end1=model(future,roundtrip)
     assert all(torch.equal(left[n],right[n]) for n in left)
     assert all(torch.equal(a,b) for a,b in zip(leaves(end0),leaves(end1)))
     assert all(torch.count_nonzero(memory[:,:8,8:]).item()==0 for recurrent,memory in end1)
     continuations.append(dict(batch=batch,prefill_length=length,continuation_length=following,input_sha256=digest_tensor(future),all_logits_bitwise_equal=True,all_states_bitwise_equal=True,all_head_choices_equal=True,final_state_sha256=state_digest(end0),roundtrip_final_state_sha256=state_digest(end1)))
  # The demonstration refuses an unqualified state with nonzero discarded fields.
  invalid=state_map(state,lambda x:x.clone());invalid[0][1][0,0,8]=1.
  try:pack(invalid)
  except ValueError:rejected=True
  else:rejected=False
  assert rejected
 for h in handles:h.remove()
 rho32=float(.5+.49*torch.tensor(1.,dtype=torch.float32))
 result=dict(status='passed',checkpoint_sha256=EXPECTED,torch=torch.__version__,cuda_execution=False,optimizer_updates=0,task_panel_observations_generated=0,source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),ROOT/'cog_agent_memory_006/models.py',ROOT/'recovered/evidence/cog040_native_sparse_impl/reference/cog040_lr_bridge/model.py',ROOT/'recovered/evidence/cog040_native_sparse_impl/reference/tinystories_recipe_intake/parameter_budget.py']},retention=dict(real_arithmetic_supremum=.99,real_arithmetic_direct_survival4096=.99**4096,real_arithmetic_half_life_supremum=math.log(.5)/math.log(.99),fp32_saturated_gate=rho32,fp32_scalar_direct_survival4096=rho32**4096,fp32_scalar_half_life=math.log(.5)/math.log(rho32),observed_gate_min=min(x['min'] for x in gate_records),observed_gate_max=max(x['max'] for x in gate_records),scope='Direct recurrent-state propagation with gates and candidate inputs held fixed; not total nonlinear/controller sensitivity or other memory channels'),padding=dict(padded_zero_floats_per_layer_per_stream=192,padded_zero_bytes_two_layers_per_stream=1536,current_logical_bytes_per_stream=8704,packed_logical_bytes_per_stream=7168,logical_reduction_fraction=1536/8704,packing_only_not_controller_layout_change=True,nonzero_padding_rejected=rejected),state_cases=records,continuation_cases=continuations,gate_observations=gate_records)
 (HERE/'STATE_LAYOUT_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({key:result[key] for key in ('status','retention','padding')},indent=2));print(json.dumps(dict(state_cases=len(records),continuation_cases=len(continuations),all_continuations_bitwise_equal=True)))

if __name__=='__main__':main()
