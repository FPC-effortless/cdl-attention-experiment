"""Build paired reports and verify native scores against each original training run."""
import json
from pathlib import Path
import statistics
import sys

def report(root,archive):
    rows={(a,s,t):json.loads((root/"results"/f"{a}-{s}-{t}.json").read_text()) for a in ("C","GQA","GRU") for s in (9731,9743,9769) for t in ("delay","record","rumor")}
    for (a,s,t),r in rows.items():
        ref=json.loads((archive/f"{a}-{s}-{t}.json").read_text())["held"]
        assert r["native"][t]["held_grids"]==ref["correct"]
        assert r["native"][t]["held_single"]==ref["single"]
    lines=["# Branching identical histories","",
           "Counts of strictly correct held grids across three seeds. Every column in a row evaluates the same frozen weights. There are 192 model–grid evaluations per column.","",
           "| Architecture | Prior training | Before suffix | Blank | Third record | Rumor | Blank→record lost / gained | Blank→rumor lost / gained |","|---|---|---:|---:|---:|---:|---:|---:|"]
    def group(a,t):return [rows[a,s,t] for s in (9731,9743,9769)]
    for a in ("C","GQA","GRU"):
        for t in ("delay","record","rumor"):
            rr=group(a,t)
            counts=[str(sum(r["native"][c]["held_grids"] for r in rr)) for c in ("before","delay","record","rumor")]
            changes=[f"{sum(r['transitions'][c]['lost'] for r in rr)} / {sum(r['transitions'][c]['gained'] for r in rr)}" for c in ("record","rumor")]
            lines.append("| "+" | ".join([a,t,*counts,*changes])+" |")
    lines+=["","## Recoverability","","Mean cross-validated single-answer accuracy on all 72 grids per seed. Each reader knows either the queried name or its source-record position. Values are percentages for before / blank / record / rumor. GQA preserved its prefix keys and values exactly on every branch.","","| Architecture | Training | Name reader | Position reader | Shuffled-label name reader |","|---|---|---|---|---|"]
    for a in ("C","GRU"):
        for t in ("delay","record","rumor"):
            rr=group(a,t)
            def values(k):
                return " / ".join(f"{100*statistics.mean(r['probes'][c+'/combined'][k]['single'] for r in rr):.1f}" for c in ("before","delay","record","rumor"))
            lines.append("| "+" | ".join([a,t,*[values(k) for k in ("name","position","shuffled")]])+" |")
    lines+=["","## COG state interventions","","Counts after replacing one component of the factual branch with the blank branch's corresponding state, before the identical question. Hybrid states can be outside the natural distribution.","","| Prior training | Branch | Actual | Blank fast | Blank protected | Blank background | Blank slow | Blank tail |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for t in ("delay","record","rumor"):
        for c in ("record","rumor"):
            rr=group("C",t)
            counts=[sum(r["native"][c+p]["held_grids"] for r in rr) for p in ("","+fast","+protected","+background","+slow","+tail")]
            lines.append("| "+" | ".join([t,c,*map(str,counts)])+" |")
    (root/"RESULTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":
    report(Path(sys.argv[1]),Path(sys.argv[2]))
