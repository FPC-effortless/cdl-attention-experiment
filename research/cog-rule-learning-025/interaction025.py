"""Full-budget matched test of the write interaction on fresh diverse-source training."""
from robust025 import *
if __name__=='__main__':
    torch.set_num_threads(1)
    while not (ROOT/'selection.json').exists():time.sleep(2)
    arm=(1,1,1)
    with ProcessPoolExecutor(3) as pool:
        if selection()!=arm:
            list(pool.map(longfit,[(s,arm,'fresh') for s in SEEDS]))
            list(pool.map(audit,[(s,arm,f'long-{s}-{name(arm)}-fresh-{n}') for s in SEEDS for n in (320,640)]))
        # Compare both interactions on an additional distribution, including toggling the new path off.
        while not all((ROOT/f'long-{s}-110-fresh-640.json').exists() for s in SEEDS):time.sleep(3)
        list(pool.map(run,[(s,a,'fresh',t) for s in SEEDS for a,t in [((1,1,0),0),(arm,0),(arm,1)]]))
