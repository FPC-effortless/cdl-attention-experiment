"""Read-only routing frequencies on previously inspected006 teacher panels.

No new episode specifications, fitting, or008 panel access. Hard route frequency
is not a measurement of actual skipped computation or task capability.
"""
import hashlib,json,math,platform,sys,time
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
STUDY=ROOT/'cog_agent_memory_006';ANALYSIS=ROOT/'cog_agent_memory_006_analysis';REMOTE=STUDY/'remote_output/cog-agent-memory-006'
sys.path.insert(0,str(STUDY))
from train import make_batch,digest_json
from evaluate import load_qualified
from observations import PHASES,FEATURE_DIM
CHECKPOINT=REMOTE/'fits/cog/complete.pt'
EXPECTED='28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273'
PANELS=[('existing_in_distribution','ID_PHASE_PROBE_PANEL.json'),('existing_short_family3','SHORT_DIAGNOSTIC_PANEL.json')]
ROLE_MEANINGS=['background_associative','direct_payload_write','direct_read','direct_zero_write']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def array_hash(t):
 a=t.detach().cpu().contiguous().numpy();h=hashlib.sha256();h.update(json.dumps([str(a.dtype),list(a.shape)]).encode());h.update(a.tobytes());return h.hexdigest()
def distribution(counts):
 counts=[int(n) for n in counts];total=sum(counts)
 p=[n/total for n in counts] if total else [0.]*len(counts)
 return dict(counts=counts,total=total,fractions=p,dominant_index=int(np.argmax(counts)) if total else None,dominant_fraction=max(p) if total else None,entropy_bits=-sum(x*math.log2(x) for x in p if x))
def summarize(joint):
 roles=joint.sum(1);addresses=joint.sum(0);direct=joint[1:].sum(0)
 return dict(events=int(joint.sum()),roles=distribution(roles),addresses_all_events=distribution(addresses),addresses_direct_selected_only=distribution(direct),joint_role_address_counts=joint.tolist(),direct_selected_events=int(direct.sum()),direct_write_events=int(roles[1]+roles[3]),direct_read_events=int(roles[2]),background_selected_events=int(roles[0]))

def main():
 start=time.monotonic();torch.set_num_threads(1);torch.set_num_interop_threads(1)
 assert sha(CHECKPOINT)==EXPECTED
 frozen=json.loads((STUDY/'launch/BUILD_RECEIPT.json').read_text())['source_hashes']
 for name,digest in frozen.items():assert sha(ROOT/name)==digest,name
 model,checkpoint=load_qualified(CHECKPOINT,torch.device('cpu'))
 assert model.arm=='cog' and len(model.blocks)==2 and FEATURE_DIM==123
 result=dict(status='running',scope='Post hoc route-frequency diagnostic on already inspected006 teacher trajectories; no task-capability or runtime-sparsity claim',checkpoint_sha256=EXPECTED,fit_identity_sha256=checkpoint['identity_sha256'],trained_events=checkpoint['counters']['events'],runtime=dict(torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),device='cpu',threads=1),scientific_fits=0,optimizer_updates=0,new_panel_specs=0,source_files_verified=len(frozen),frozen_source_hashes=frozen,analysis_script_sha256=sha(__file__),role_order=ROLE_MEANINGS,address_indices=list(range(8)),observable_phase_order=list(PHASES),route_formula='type_logits,key_logits,value_logits = model.roles(model.encoder(current_observation)).split((4,8,8), -1); role=argmax(softmax(type_logits)); address=argmax(softmax(key_logits))',shared_routes_across_layers=True,native_recurrent_state_is_not_a_direct_router_input=True,current_observation_contains_public_packet_and_previous_external_read_receipt=True,padding_excluded=True,panels={},missing_optional_panel='PHASE_PROBE_PANEL.json absent; selected existing ID_PHASE_PROBE_PANEL.json and SHORT_DIAGNOSTIC_PANEL.json only')
 with torch.inference_mode():
  for name,filename in PANELS:
   path=ANALYSIS/filename;plan=json.loads(path.read_text());specs=plan['specs'];assert len(specs)==32
   assert digest_json(specs)==plan['panel_sha256']
   if filename=='SHORT_DIAGNOSTIC_PANEL.json':
    prior=json.loads((ANALYSIS/'PHASE_PROBE.json').read_text())
    assert specs==prior['fresh_specs']
   joints={phase:np.zeros((4,8),dtype=np.int64) for phase in PHASES}
   batches=[];episodes=[]
   for begin in range(0,len(specs),16):
    group=specs[begin:begin+16]
    x,targets,valid,corpus_digest,lengths=make_batch(group,torch.device('cpu'))
    assert torch.equal(x[valid,:4].sum(-1),torch.ones(int(valid.sum())))
    assert torch.all((x[valid,:4]==0)|(x[valid,:4]==1))
    enc=model.encoder(x);role_logits,address_logits,_=model.roles(enc).split((4,8,8),-1)
    roles=role_logits.softmax(-1).argmax(-1);addresses=address_logits.softmax(-1).argmax(-1)
    # Verify direct argmax and hard(one-hot) implementation choices coincide.
    assert torch.equal(roles,role_logits.argmax(-1)) and torch.equal(addresses,address_logits.argmax(-1))
    chunk_roles=[];chunk_addresses=[]
    for offset in range(0,x.shape[1],128):
     rr,aa,_=model.roles(model.encoder(x[:,offset:offset+128])).split((4,8,8),-1)
     chunk_roles.append(rr.softmax(-1).argmax(-1));chunk_addresses.append(aa.softmax(-1).argmax(-1))
    assert torch.equal(torch.cat(chunk_roles,1)[valid],roles[valid])
    assert torch.equal(torch.cat(chunk_addresses,1)[valid],addresses[valid])
    phases=x[...,:4].argmax(-1)
    for index,phase in enumerate(PHASES):
     active=valid&(phases==index)
     counts=torch.bincount((roles[active]*8+addresses[active]),minlength=32).reshape(4,8).numpy()
     joints[phase]+=counts
    batches.append(dict(specs=group,teacher_batch_digest=corpus_digest,feature_tensor_sha256=array_hash(x),valid_tensor_sha256=array_hash(valid),role_indices_sha256=array_hash(roles[valid]),address_indices_sha256=array_hash(addresses[valid]),chunk128_route_choices_equal_full_batch=True,shape=list(x.shape),valid_events=int(valid.sum()),padding_events=int(valid.numel()-valid.sum()),lengths=lengths))
    for row,(spec,length) in enumerate(zip(group,lengths)):
     per={}
     for index,phase in enumerate(PHASES):
      active=valid[row]&(phases[row]==index)
      counts=torch.bincount((roles[row][active]*8+addresses[row][active]),minlength=32).reshape(4,8).numpy()
      per[phase]=summarize(counts)
     assert sum(v['events'] for v in per.values())==length
     episodes.append(dict(spec=spec,events=length,feature_sha256=array_hash(x[row,:length]),by_phase=per))
   all_joint=sum(joints.values());total=sum(length for b in batches for length in b['lengths'])
   assert int(all_joint.sum())==total
   panel=dict(source_file=str(path.relative_to(ROOT)),source_file_sha256=sha(path),panel_spec_sha256=digest_json(specs),specs=specs,episodes=len(specs),valid_events=total,padding_events_excluded=sum(b['padding_events'] for b in batches),batch_size=16,all_events=summarize(all_joint),by_phase={phase:summarize(joints[phase]) for phase in PHASES},batches=batches,episode_breakdown=episodes)
   result['panels'][name]=panel
   print(json.dumps(dict(panel=name,events=total,role_counts=panel['all_events']['roles']['counts'],by_phase={phase:dict(events=p['events'],role_counts=p['roles']['counts'],direct_address_counts=p['addresses_direct_selected_only']['counts']) for phase,p in panel['by_phase'].items()})),flush=True)
   (HERE/'ROUTE_COUNTS.json').write_text(json.dumps(result,indent=2)+'\n')
 result['status']='complete';result['wall_seconds']=time.monotonic()-start
 result['qualifications']=['Teacher memory operations generate observations; these frequencies are not own-choice trajectories or goal-retention accuracy.','Current observation includes an external read receipt; current-observation routing is not evidence that all information is memory-free.','The same role/address tensors feed both COG blocks, but each block has its own state and transformations.','All-event address counts include background-role events where the direct address is not selected for output/write; use direct-selected counts for direct-slot usage.','The eager implementation computes recurrent, direct-slot and background expressions before masking; sparse hard selections do not demonstrate conditional work skipping.','Role3 is a zero-payload write to the chosen direct slot in this implementation; role names describe arithmetic, not supervised semantic labels.','Post hoc diagnostic on one completed training seed and two already inspected panels; no new generalization evidence.']
 (HERE/'ROUTE_COUNTS.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(dict(status='complete',wall_seconds=result['wall_seconds'],source_files_verified=len(frozen),total_valid_events=sum(p['valid_events'] for p in result['panels'].values()))))

if __name__=='__main__':main()
