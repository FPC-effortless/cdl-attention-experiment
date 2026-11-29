"""Coordinate remaining audits after each upstream checkpoint has finished."""
from owners import *
import time
import confirm,transplant
def wait(paths):
    while not all(p.exists() for p in paths):time.sleep(2)
def work(job):
    seed,tag=job
    if tag.startswith('mix-'):wait([ROOT/(tag+'.json')])
    confirm.evaluate((seed,tag))
def main():
    with ProcessPoolExecutor(3) as pool:
        jobs=[(seed,f'mix-{seed}-{mode}') for mode in ('control','mixed') for seed in s.SEEDS]
        fs=[pool.submit(work,j) for j in jobs]
        wait([ROOT/f'{family}-{seed}-{m}.json' for family,modes in [('hard',('native','calibrated')),('value',('binding','position','control')),('prime',('none','freeze','shuffle','tune'))] for seed in s.SEEDS for m in modes])
        best=confirm.choose()
        for seed in s.SEEDS:
            tag=best.format(seed)
            if not (ROOT/f'confirm-{seed}-{tag}.json').exists():fs.append(pool.submit(confirm.evaluate,(seed,tag)))
            fs.append(pool.submit(transplant.run,(seed,tag)))
        for future in fs:future.result()
if __name__=='__main__':
    torch.set_num_threads(1);main()
