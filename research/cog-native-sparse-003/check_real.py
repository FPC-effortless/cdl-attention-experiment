"""Engineering checks on one authentic article; no scientific fit or score."""
import copy,json
from pathlib import Path
import torch
from spars_transition import install,restore,set_mix,route_penalty
from checkpoint_adapter import build_reference,state_bytes
torch.set_num_threads(2)
torch.manual_seed(17)
source=Path('cog-jepa-001/data/LOCAL_DWIE.jsonl')
doc=next(r for r in map(json.loads,source.open()) if r['fold']=='train')
x=torch.tensor([list(doc['text'].encode()[:65])])
ref=build_reference().eval()
trial=install(copy.deepcopy(ref)).eval()
with torch.no_grad():
    a,s=ref(x[:,:-1],carry=True); b,t=trial(x[:,:-1],carry=True)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert state_bytes(s)['logical_bytes']==state_bytes(t)['logical_bytes']
    set_mix(trial,1)
    b,t=trial(x[:,:-1],carry=True)
    p,u=trial(x[:,:29],carry=True);q,v=trial(x[:,29:-1],u,carry=True)
    torch.testing.assert_close(torch.cat([p,q],1),b,rtol=2e-4,atol=3e-5)
    assert state_bytes(s)['logical_bytes']==state_bytes(v)['logical_bytes']
    payload=dict(architecture='cog040-trainable-spars-v1',active_groups=4,mix=1.,model=trial.state_dict())
    revived=restore(build_reference,payload)
    torch.testing.assert_close(revived(x[:,:-1]),b,rtol=0,atol=0)
trial.train();set_mix(trial,.5)
loss=torch.nn.functional.cross_entropy(trial(x[:,:-1]).flatten(0,1),x[:,1:].flatten())+.01*route_penalty(trial)
loss.backward()
for layer in trial.core.blocks:
    grad=layer.ff.router.weight.grad
    assert torch.isfinite(grad).all() and grad.norm()>0
    assert abs(layer.ff.last_hard_fraction.sum()-1)<1e-6
print(json.dumps(dict(article=doc['id'],dense_initial_parity=True,sparse_causal_chunk_equivalence=True,
    checkpoint_restore_equal=True,router_gradients_nonzero=True,real_tokens=x.numel(),carry=state_bytes(v)['logical_bytes'],
    new_parameters=sum(p.numel() for p in trial.parameters())-sum(p.numel() for p in ref.parameters()),training_updates=0)))
