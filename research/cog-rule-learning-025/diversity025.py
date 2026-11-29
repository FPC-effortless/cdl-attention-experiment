"""Carry one diverse-source, mixed-distance arm to full budget even if the short screen rejects it."""
from check025 import *
if __name__=='__main__':
    torch.set_num_threads(1)
    while not (ROOT/'selection.json').exists():time.sleep(2)
    arm=(1,1,0)
    winner=selection()
    if winner!=arm:
        with ProcessPoolExecutor(3) as pool:
            jobs=[(seed,arm,mode) for mode in ('fresh','replay') for seed in SEEDS]
            list(pool.map(longfit,jobs))
            list(pool.map(audit,[(seed,arm,f'long-{seed}-{name(arm)}-{mode}-{n}') for seed,_,mode in jobs for n in (320,640)]))
