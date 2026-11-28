"""Validate matched exposures, track acquisition/forgetting, and measure finite support."""
import json
import sys
from collections import Counter
from pathlib import Path
from support import support


def metrics(r):
    events=r["events"];counts=Counter();ever=set();previous={}
    assert len(events)==256
    assert set(Counter((e["d"],e["i"]) for e in events).values())=={32}
    for step,e in enumerate(events):
        assert e["step"]==step and e["d"]==step%2
        key=(e["d"],e["i"])
        for j,(before,after) in enumerate(zip(e["before"],e["after"])):
            k=(*key,j);dom=["s","e"][key[0]]
            if after:ever.add(k)
            counts["gain_"+dom]+=int(after and not before)
            if k in previous and previous[k][0]:
                counts["opportunities_"+dom]+=1
                counts["lost_"+dom]+=1-before
            previous[k]=(after,step)
    for d,dom in enumerate(("s","e")):
        counts["ever_"+dom]=sum(k[0]==d for k in ever)
        counts["end_"+dom]=sum(map(sum,r["terminal"][d]))
        counts["held_"+dom]=r["held"][("symbol","english")[d]]["grids"]
    assert len(r["cubes"])==48
    for cube in r["cubes"]:
        p,y=cube["pred"],cube["truth"]
        assert len(set(cube["prompts"]))==8 and support(y)==7
        m=support(p)
        counts["all_three"]+=m==7;counts["exact_cube"]+=p==y
        counts["constant"]+=m==0
        for bit,name in ((1,"query"),(2,"B"),(4,"A")):
            for i in range(8):
                if i&bit:continue
                j=i^bit
                relevant_here=y[i]!=y[j];changed=p[i]!=p[j]
                counts["changed/"+name+"/"+str(relevant_here)]+=changed
                counts["both_correct/"+name+"/"+str(relevant_here)]+=p[i]==y[i] and p[j]==y[j]
                counts["total/"+name+"/"+str(relevant_here)]+=1
    return counts


def report(root):
    summary={};lines=["# Practice schedule and finite-support results","",
        "Three seeds in each row. Training columns count distinct grids per fit and sum across seeds. Held grids are reused across fits. The ever column refers to success immediately after a practice update. The lost column counts transitions from a successful post-update test to an unsuccessful pre-update test at the next visit. Its denominator is the number of such revisits after success.","",
        "| Model | Schedule | Symbol ever /24 | Symbol final /24 | Symbol lost / revisited | English ever /24 | English final /24 | English lost / revisited | Held symbol /576 | Held English /576 | Three variables /144 | All eight answers /144 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ("C","GQA","GRU"):
        for mode in ("consecutive","spaced","full_pass"):
            totals=Counter()
            for seed in (9731,9743,9769):
                r=json.loads((root/"results"/f"{arm}-{seed}-{mode}.json").read_text())
                assert (r["arm"],r["seed"],r["schedule"])==(arm,seed,mode)
                v=metrics(r);totals.update(v)
                summary[f"{arm}-{seed}-{mode}"]=dict(v,exposure=r["exposure"],replay=r["replay"])
            cells=[arm,mode]
            for d in ("s","e"):
                cells.extend([str(totals["ever_"+d]),str(totals["end_"+d]),f"{totals['lost_'+d]}/{totals['opportunities_'+d]}"])
            cells.extend(str(totals[k]) for k in ("held_s","held_e","all_three","exact_cube"))
            lines.append("| "+" | ".join(cells)+" |")
    for seed in (9731,9743,9769):
        assert len({(d["exposure"],d["replay"]) for k,d in summary.items() if f"-{seed}-" in k})==1
    return summary,"\n".join(lines)+"\n"
if __name__=="__main__":
    root=Path(sys.argv[1]);s,t=report(root);(root/"summary.json").write_text(json.dumps(s,indent=2));(root/"RESULTS.md").write_text(t)
