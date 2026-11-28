"""Audit episode labels, inference parity, first-layer math and matched conditions."""
from pathlib import Path
import json
import re
import sys
import numpy as np
from measure import episodes

def verify(root):
    for seed in (9731,9743,9769):
        rows=list(episodes(seed))
        assert len(rows)==512
        assert len(set(rows))==512
        for prefix,subject,other,old,keep,new in rows:
            facts={n:int(v) for n,v in re.findall(r"Log: *(\w+):(\d)\.",prefix)}
            assert facts=={subject:old,other:keep} and new not in facts.values()
            for source in ("Log","Fib"):
                text=f"{source}: {subject}:{new}. "
                assert len(text)==12 and text[9]==str(new)
                if source=="Log": revised={**facts,subject:new}
                else: revised=facts.copy()
                assert revised[other]==keep and revised[subject]==(new if source=="Log" else old)
        for arm in ("C","GQA","GRU"):
            for t in ("delay","record","rumor"):
                d=json.loads((root/"results"/f"{arm}-{seed}-{t}.json").read_text())
                assert (arm,seed,t)==(d["arm"],d["seed"],d["training"])
                assert d["rows"]==[list(r[1:]) for r in rows]
                assert d["parity"]<.002
                assert all(np.shape(x)==(512,2) for x in d["pred"].values())
                if arm=="C":
                    assert d["delta_error"]<1e-5
                    for k in ("key","rate","payload"):
                        assert d["geometry"]["log_fib_maxdiff_"+k]["max"]==0
    print("Verified 27 runs, 512 episodes per checkpoint, source contrasts, digit position, native parity and delta reconstruction.")
if __name__=="__main__":
    verify(Path(sys.argv[1]))
