"""Test diversity of identity spellings at fixed examples, parents and continuation budget."""
import os,json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import sweep as s
import lag_search as ls
import conditioned as c
from confirm import NAMES2
BLOCK=set(s.TEST_NAMES+s.DEV_NAMES+tuple(s.NAMES)+s.TRAIN_NAMES+sum(NAMES2,()))
def roster(step):
    rng=np.random.default_rng(18015+step);values=[]
    while len(values)<4:
        w=chr(65+int(rng.integers(26)))+''.join(chr(97+int(j)) for j in rng.integers(26,size=2))
        if w not in BLOCK and w not in values:values.append(w)
    return tuple(values)
CASES=((9731,9731),(9731,13115),(9731,34115),(9743,9743),(9769,9769))
def fit(job):
    seed,initial,wide=job;i=json.loads((s.ROOT/"cond_audit.json").read_text())["best"]
    def load(seed,i):
        m=c.build(seed,i,initial)
        p=f"cond-{i}-{seed}.pt" if initial==seed else f"repeat{initial}-{i}-{seed}.pt"
        m.load_state_dict(torch.load(s.ROOT/"weights"/p,weights_only=True));return m
    ls.build=load;ls.CONFIGS=[(64,.001)]*3;prefix=f"names{wide}_{initial}"
    ls.train(("long",seed,i,384),prefix=prefix,roster=roster if wide else None)
    m=load(seed,i);m.load_state_dict(torch.load(s.ROOT/"weights"/f"{prefix}-{i}-{seed}.pt",weights_only=True))
    return s.assess(m,seed,True,True)
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.old.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    jobs=[(seed,initial,wide) for wide in (0,1) for seed,initial in CASES]
    with ProcessPoolExecutor(4) as ex:r=list(ex.map(fit,jobs))
    (s.ROOT/"name_repeat.json").write_text(json.dumps({f"{seed}:{initial}:{wide}":a for (seed,initial,wide),a in zip(jobs,r)},separators=(",",":")))
