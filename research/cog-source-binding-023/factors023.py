"""Check the two individual data-diversity interventions on the locked repeated-value panel."""
from independent import SEEDS, ProcessPoolExecutor, test, torch
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(test,[(seed,arm) for seed in SEEDS for arm in ('1-0-0','0-1-0')]))
