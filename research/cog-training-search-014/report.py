"""Collect results by seed. Counts are paired observations and descriptive."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent
seeds=(9731,9743,9769)
def read(p):return json.loads((ROOT/p).read_text())
def metrics(rows):
    return {**{k:sum(r[k] for r in rows) for k in ("strict","n","binding","grids","target","bystander","reword")},
            "by_seed":[r["strict"] for r in rows],"bpb":float(np.mean([r["bpb"] for r in rows]))}
def paired(a,b):
    aa=np.concatenate([r["strict_flags"] for r in a]).astype(bool)
    bb=np.concatenate([r["strict_flags"] for r in b]).astype(bool)
    return dict(gained=int((aa&~bb).sum()),lost=int((~aa&bb).sum()))
if __name__=="__main__":
    ext=read("extended.json");stress=read("stress_final.json");final={}
    for arm in ("C","GQA","GRU"):
        parent=[read(f"out/audit-2-{arm}-{s}.json") for s in seeds]
        ref=[ext[f"{arm}-matched_ce-{s}"] for s in seeds];pick=[ext[f"{arm}-selected-{s}"] for s in seeds]
        final[arm]=dict(parent=metrics(parent),matched=metrics(ref),selected=metrics(pick),versus_parent=paired(pick,parent),versus_matched=paired(pick,ref))
    out={}
    for k,source in stress[str(seeds[0])].items():
        out[k]={label:sum(sum(stress[str(s)][k][label]) for s in seeds) for label in source}
    assert out["selected"]["normal"]==final["C"]["selected"]["strict"]
    (ROOT/"report.json").write_text(json.dumps(dict(scores=final,stress=out),indent=2))
