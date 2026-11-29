"""Reconstruct experiment 014 comparators and apply identical mixed-load training."""
import json,os
from concurrent.futures import ProcessPoolExecutor
import torch
import sweep as s
def run(job):
    arm,seed=job;c=json.loads((s.PREV/"selection.json").read_text())["chosen"]
    m=s.old.build_model(arm,seed);m.load_state_dict(torch.load(s.old.PARENT/"weights"/f"{arm}-{seed}-even.pt",weights_only=True))
    s.old.train_model(m,seed,c,384);ref=s.assess(m,seed,True,True)
    archived=json.loads((s.PREV/"extended.json").read_text())[f"{arm}-selected-{seed}"]["strict_flags"]
    assert ref["normal"]==archived
    s.fit(m,seed,(1,1,1,False),256);after=s.assess(m,seed,True,True)
    (s.ROOT/"results"/f"baseline-{arm}-{seed}.json").write_text(json.dumps(dict(parent=ref,adapted=after),separators=(",",":")))
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.old.CORP=s.old.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,[(arm,seed) for arm in ("GQA","GRU") for seed in s.SEEDS]))
