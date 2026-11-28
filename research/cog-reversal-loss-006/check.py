"""Known-answer loss checks and validation of the completed matched runs."""
import json
import sys
from pathlib import Path
from run import F, margins, reversal, torch


def validate(directory):
    y=torch.tensor([48,49,49,48,50,51,51,50])
    z=torch.zeros(8,288,requires_grad=True)
    baseline=reversal(z,y)
    assert torch.allclose(baseline,torch.tensor(2.).log())
    gradient,=torch.autograd.grad(baseline,z)
    assert (gradient[torch.arange(8),y]<0).all()
    oracle=F.one_hot(y,288).float()*8
    assert (margins(oracle,y)==8).all() and reversal(oracle,y)<0.001
    assert reversal(-oracle,y)>8
    for permutation in ([2,3,0,1],[1,0,3,2]):
        ix=torch.tensor(permutation+[p+4 for p in permutation])
        assert torch.allclose(reversal(oracle[ix],y[ix]),reversal(oracle,y))
    for seed in (9731,9743,9769,9791):
        digests=set()
        for arm in ("C","GQA","GRU"):
            for w in (0,1):
                r=json.loads((directory/f"{arm}-{seed}-{w}.json").read_text())
                assert (r["seed"],r["arm"],r["weight"],r["steps"])==(seed,arm,w,256)
                digests.add((r["ordered_sha"],r["replay_sha"]))
                assert all(x["worlds"]==256 for x in r["train"].values())
                assert all(x["worlds"]==192 for x in r["held"].values())
        assert len(digests)==1
    print("Loss orientation, matched batches, replay and denominators verified.")

if __name__=="__main__":
    validate(Path(sys.argv[1]))
