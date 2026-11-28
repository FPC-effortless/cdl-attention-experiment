"""Aggregate paired traces after checking membership and native outputs."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

def summarize(root):
    totals=defaultdict(Counter)
    for p in sorted((root/"results").glob("*.json")):
        d=json.loads(p.read_text())
        assert len(d["rows"])==384
        for r in d["rows"]:
            y=r["truth"];a=r["prediction"];before=r["before"]
            official,rumor=r["target_logit_gaps"]
            early=r["source"]>0;late=r["record"]>0
            metrics=dict(n=1,source=early,record=late,both=early and late,
                         both_correct_before=before==y[2:],query_same_both=a[0]==a[1] and a[2]==a[3],
                         source_same_target=a[0]==a[2],target_pair_correct=a[0]==y[0] and a[2]==y[2],
                         bystander_pair_correct=a[1]==a[3]==y[1],strict=a==y,
                         positive_margin_shift=official>rumor,
                         correctly_rank_two_digits=official>0>rumor,
                         both_aligned_but_same_target=early and late and a[0]==a[2],
                         correct_before_but_same_target=before==y[2:] and a[0]==a[2])
            if p.stem.startswith("depth"):
                totals[p.stem].update(metrics)
            else:
                totals[r["group"]].update(metrics)
                totals[f'{d["seed"]}-{r["group"]}'].update(metrics)
    assert [totals[k]["n"] for k in ("unresolved","eligible","success","practiced")]==[947,84,121,1152]
    for k in ("depth-1m","depth-10m"): assert totals[k]["n"]==384
    (root/"summary.json").write_text(json.dumps(totals,indent=2))
if __name__=="__main__":summarize(Path(sys.argv[1]))
