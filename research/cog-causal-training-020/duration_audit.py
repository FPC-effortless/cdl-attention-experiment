"""Apply the same joint panels to the two long-budget controls."""
from causal_fit import *
import fresh,time
def run(job):
    seed,arm=job
    fresh.ROOT=ROOT/'duration384'
    fresh.run((seed,arm,0))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:
        pending={(seed,arm) for seed in s.SEEDS for arm in ('ordinary','paired')};fs=[]
        while pending:
            for seed,arm in sorted(pending):
                if (ROOT/'duration384'/f'audit-{seed}-{arm}-0.json').exists():
                    fs.append(ex.submit(run,(seed,arm)));pending.remove((seed,arm))
            if pending:time.sleep(3)
        for f in fs:f.result()
