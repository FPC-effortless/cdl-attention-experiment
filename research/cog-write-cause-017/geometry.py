"""Exhaustive balanced name-by-digit factorial at the native local write encoder."""
from factors import *
import itertools
torch.set_num_threads(1)
out={}
with torch.inference_mode():
    for seed in s.SEEDS:
        m=s.setup(seed,False).eval();xs=s.old.ids([f"Log: {name}:{v}" for name in s.NAMES for v in range(4)])
        a=terms(m,xs,None);k=a['k'][:,-1].reshape(4,4,-1);g=(a['g']*a['r'])[:,-1].reshape(4,4)
        other=list(itertools.permutations(range(4),2))
        def sim(pair):return float(torch.stack([(x*y).sum() for x,y in pair]).mean())
        out[seed]=dict(mean_gate=float(g.mean()),min_gate=float(g.min()),max_gate=float(g.max()),
                       same_person_other_digit=sim((k[n,i],k[n,j]) for n in range(4) for i,j in other),
                       same_digit_other_person=sim((k[i,n],k[j,n]) for n in range(4) for i,j in other))
Path(__file__).with_name("geometry.json").write_text(json.dumps(out,indent=2))
