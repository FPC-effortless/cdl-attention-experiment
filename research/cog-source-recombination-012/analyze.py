"""Audit separation and summarize strict four-answer scores at the cell and fact level."""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from recombine import data, order, parity, format_episode, FAMILIES, FOLDS, NAMES
from fit import design,render

def audit(seed):
    train,held=data(seed);ancestor,_=design(seed)
    exposures={}
    earlier={s for w in ancestor for s,_ in render(w,"familiar")}
    for fold in FOLDS:
        schedule=list(order(train,fold,seed))
        counts=Counter((train[i][5],f) for i,f in schedule)
        assert set(Counter(i for i,f in schedule).values())=={8}
        assert set(Counter(f for i,f in schedule).values())=={128}
        assert set(Counter(train[i][5] for i,f in schedule).values())=={128}
        assert len(counts)==(16 if fold=="full" else 8)
        exposures[fold]=set(counts)
        present={text for i,f in schedule for text,_ in format_episode(train[i],f)}
        assert not present.intersection(earlier)
        for w in held:
            for f in range(4):
                for t,y in format_episode(w,f):
                    assert t not in present
                    history,query=t.split("What code for ")
                    chunks=re.findall(r"(\w+): +(\w+):(\d)\. ",history)
                    assert len(chunks)==3
                    facts={name:int(v) for mark,name,v in chunks if mark in ("Log",FAMILIES[f][0])}
                    assert facts[query[:-1]]+48==y
    assert not exposures["even"]&exposures["odd"]
    assert exposures["even"]|exposures["odd"]==exposures["full"]

def stats(pred,worlds,fold):
    y=np.array([[v-48 for _,v in format_episode(w,f)] for w in worlds for f in range(4)])
    p=np.array(pred);ok=p==y;right=ok.all(1).reshape(-1,4)
    seen=np.array([[fold=="full" or parity(w,f)==int(fold=="odd") for f in range(4)] for w in worlds])
    return dict(seen=int(right[seen].sum()),seen_n=int(seen.sum()),novel=int(right[~seen].sum()),novel_n=int((~seen).sum()),
                all_families=int(right.all(1).sum()),facts=len(worlds),
                both_novel=int((right|seen).all(1).sum()) if fold!="full" else None,
                by_family=[int(right[:,f][~seen[:,f]].sum()) for f in range(4)],
                source_switch=int(ok[~seen.ravel()][:,[0,2]].all(1).sum()))

def report(root):
    result={};hdr=["# Source–name recombination results","","Counts are strict successes across both sources and both questions. Each split-fit panel contains 192 fresh episodes with practiced pairings and 192 with withheld pairings. A full-exposure fit has 384 fresh episodes and no withheld pairings.","","| Arm | Fold | Practiced pairs on practiced facts | Practiced pairs on fresh facts | Withheld pairs on fresh facts | Parent on withheld | Fresh facts correct under all four families | Withheld successes by seed |","|---|---|---:|---:|---:|---:|---:|---|"]
    for s in (9731,9743,9769):audit(s)
    for arm in ("C","GQA","GRU"):
        for fold in FOLDS:
            values=[]
            for seed in (9731,9743,9769):
                train,held=data(seed)
                r=json.loads((root/"results"/f"{arm}-{seed}-{fold}.json").read_text())
                assert (arm,seed,fold)==(r["arm"],r["seed"],r["fold"])
                assert r["weights_sha"]==hashlib.sha256((root/"weights"/f"{arm}-{seed}-{fold}.pt").read_bytes()).hexdigest()
                x={k:stats(r[k],w,fold) for k,w in (("practiced_facts",train),("baseline",held),("fresh_facts",held))}
                result[f"{arm}-{seed}-{fold}"]=x;values.append(x)
            def ratio(k,n,t):
                return f"{sum(r[k][n] for r in values)}/{sum(r[k][t] for r in values)}"
            cells=[arm,fold,ratio("practiced_facts","seen","seen_n"),ratio("fresh_facts","seen","seen_n"),
                   ratio("fresh_facts","novel","novel_n") if fold!="full" else "—",ratio("baseline","novel","novel_n") if fold!="full" else "—",ratio("fresh_facts","all_families","facts"),
                   str([r["fresh_facts"]["novel"] for r in values]) if fold!="full" else "—"]
            hdr.append("| "+" | ".join(cells)+" |")
    for seed in (9731,9743,9769):
        for fold in FOLDS:
            runs=[json.loads((root/"results"/f"{a}-{seed}-{fold}.json").read_text()) for a in ("C","GQA","GRU")]
            assert len({x["training_sha"] for x in runs})==1
    (root/"summary.json").write_text(json.dumps(result,indent=2))
    (root/"RESULTS.md").write_text("\n".join(hdr)+"\n")
if __name__=="__main__":report(Path(sys.argv[1]))
