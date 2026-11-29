"""Measure route activation and actual strict scores immediately after reopening."""
from gate import initialize
from repair import *
torch.set_num_threads(1)
out={}
with torch.inference_mode():
    for mode in (0,1):
        seed=9731
        m=initialize(seed,mode).eval()
        p=m.parent
        x=s.old.ids([f"Log: {n}:{d}" for n in s.NAMES for d in range(4)])
        h,_,ax=p.local(x,p.core.emb)
        l=p.core.blocks[0]
        raw=l.write(l.norm(h)[:,-1]).squeeze(-1)
        sigmoid=raw.sigmoid()
        gate=sigmoid.square()
        scores=s.assess(m,seed,False,False)
        out[mode]=dict(gate=gate.mean().item(),slope=(2*gate*(1-sigmoid)).mean().item(),
                       scores={k:sum(v) for k,v in scores.items()})
(ROOT/"gate-probe.json").write_text(json.dumps(out,indent=2))
