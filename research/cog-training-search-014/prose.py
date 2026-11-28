"""Independent longer prose check for COG finalists on shared unseen windows."""
import json,math,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch.nn import functional as F
import search as s

@torch.inference_mode()
def test(seed):
    h=json.loads((s.HERE/"horizon.json").read_text())["horizon"]
    recovery=json.loads((s.HERE/"recovery.json").read_text())
    m=s.build_model("C",seed);rng=np.random.default_rng(621909)
    windows=[torch.from_numpy(s.CORP.batch("dev",rng,8,128)) for _ in range(64)]
    out={}
    for label,path in (("parent",s.PARENT/"weights"/f"C-{seed}-even.pt"),
                       ("interpolated",s.WEIGHTS/f"interpolated-{seed}.pt"),
                       ("selected",s.WEIGHTS/f"curve-selected-{seed}-{h}.pt"),
                       ("matched_ce",s.WEIGHTS/f"curve-matched_ce-{seed}-{h}.pt"),
                       ("recovery",s.WEIGHTS/f"recover-{seed}-{recovery['index']}-{recovery['horizon']}.pt")):
        m.load_state_dict(torch.load(path,weights_only=True));m.eval()
        out[label]=[F.cross_entropy(m(a[:,:-1]).flatten(0,1),a[:,1:].flatten()).item()/math.log(2) for a in windows]
    return out
if __name__=="__main__":
    torch.set_num_threads(1);s.CORP=s.load_corpus(os.environ.get("COG_CORPUS","trace_corpus"))
    with ProcessPoolExecutor(3) as ex:r=dict(zip(s.SEEDS,ex.map(test,s.SEEDS)))
    (s.HERE/"prose.json").write_text(json.dumps(r))
