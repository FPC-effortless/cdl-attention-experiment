"""Matched early-freeze conditions on the independent 018 spelling panels."""
from search19 import *
import transfer
def run(job):
    seed,c=job
    m=s.setup(seed,False)
    m.load_state_dict(torch.load(ROOT/f"model-{seed}-{c}-1.pt",weights_only=True))
    orig=s.setup
    try:
        s.setup=lambda seed,gate:m
        transfer.ROOT=ROOT/f"fresh-{c}"
        transfer.ROOT.mkdir(exist_ok=True)
        transfer.run((seed,-1))
    finally:s.setup=orig
if __name__=="__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(6) as ex:list(ex.map(run,[(seed,c) for c in (0,.2) for seed in s.SEEDS]))
