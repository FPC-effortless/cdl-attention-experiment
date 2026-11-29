"""Run the fixed six newly reserved pairs on the completed-word ablation as well."""
import os,json
from concurrent.futures import ProcessPoolExecutor
import torch
import sweep as s
from blind_sources import run
if __name__=="__main__":
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:r=list(ex.map(run,[(seed,"completed") for seed in s.SEEDS]))
    (s.ROOT/"completed_sources.json").write_text(json.dumps(dict(zip(s.SEEDS,r)),separators=(",",":")))
