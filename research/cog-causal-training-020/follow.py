"""Full joint tests and frozen bank-swap assay for each completed continuation."""
import time
from causal_fit import *
import fresh
import trace
def launch(job):
    seed,tag,do_trace=job
    arm,o=tag.split('-')
    if do_trace:trace.run((seed,tag))
    fresh.run((seed,arm,int(o)))
if __name__=='__main__':
    torch.set_num_threads(1)
    tags=['ordinary-0','paired-0','transplant-0','full-0','curriculum-0']
    with ProcessPoolExecutor(4) as pool:
        pending={(s0,t) for s0 in s.SEEDS for t in tags};fs=[]
        while pending:
            for seed,t in sorted(pending):
                if (ROOT/f'audit-{seed}-{t}.json').exists():
                    fs.append(pool.submit(launch,(seed,t,True)));pending.remove((seed,t))
            if pending:time.sleep(3)
        for f in fs:f.result()
