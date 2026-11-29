"""Audit hard background read routing during the actual question."""
from search19 import *
@torch.inference_mode()
def run(seed):
    m=s.setup(seed,False).eval();p=m.parent;l=p.core.blocks[0]
    x=s.old.ids(['. What code for '+n+'?' for n in s.NAMES])
    h,_,ax=p.local(x,p.core.emb);u=l.norm(h)
    role=ax[0].argmax(-1);gain=l.combine(u).sigmoid()
    return dict(question='What code for NNN?',suffix_positions=(role[:,2:]==0).int().tolist(),num_active=(role[:,2:]==0).sum(1).tolist(),final_role=role[:,-1].tolist())
if __name__=="__main__":
    torch.set_num_threads(1)
    (ROOT/'suffix.json').write_text(json.dumps({seed:run(seed) for seed in s.SEEDS},indent=2))
