"""Replay any absent primary test panels directly from unchanged saved weights."""
from learn025 import *
import time
if __name__=='__main__':
    torch.set_num_threads(1)
    while len(list(ROOT.glob('long-*-640.json')))<15:time.sleep(5)
    jobs=[]
    for seed in SEEDS:
        jobs.extend([(seed,(0,0,0),'parent'),(seed,(0,0,0),f'screen-{seed}-000')])
        for p in ROOT.glob(f'long-{seed}-*.pt'):
            arm=tuple(map(int,p.stem.split('-')[2]))
            jobs.append((seed,arm,p.stem))
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(audit,[job for job in jobs if not (ROOT/f'test-{job[0]}-{job[2]}.json').exists()]))
