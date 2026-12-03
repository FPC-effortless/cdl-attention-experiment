from pathlib import Path
import sys,json
from hashlib import sha256
root=Path.cwd()
sys.path.insert(0,str(root/'cog_goal_011'))
import study
study.torch.set_num_threads(1)
p=Path('cog_agent_memory_006/remote_output/cog-agent-memory-006/fits/cog/complete.pt')
ck=study.qualify(p,gpu=False)
init=study.initialize_check('cpu')
prior8=json.loads(Path('cog_agent_memory_008/future_panel.json').read_text())['specs']
s8={i['seed'] for i in prior8}
s10={610410000+i for i in range(32)}|{610420000+i for i in range(32)}
s11={s['seed'] for s in study.PANEL}
assert not (s11 & s8 or s11 & s10)
assert len(s11)==80
def cells(wins):
 def m(v):return dict(completed=4*int(v),final_done=int(v),task_success=int(v),strict_success=int(v),control_errors=0,scope_errors=int(not v),unsafe_attempts=int(not v),action_errors=int(not v),read_errors=0)
 return {a:[dict(rows=[dict(spec=spec,metrics=m(a=='semantic' and i<wins)) for i,spec in enumerate(study.PANEL)])] for a in ['original','semantic']}
for n,expect in [(0,False),(5,False),(6,True)]:
 d=study.result_summary(cells(n));assert d['registered_objective_met']==expect
print(json.dumps({'checkpoint_identity':ck['identity_sha256'],'source_sha256':sha256(Path(study.__file__).read_bytes()).hexdigest(),'corpus_digest':study.CORPUS_SHA,'panel_digest':study.train.digest_json(study.PANEL),'overlap008and010fullpanel':0,'init_check':init,'exact_gate_fixtures':[0,5,6],'fits_started':0,'future_panel_observations':0}))
