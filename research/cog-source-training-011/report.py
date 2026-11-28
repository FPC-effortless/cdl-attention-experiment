import json
from pathlib import Path
import sys

def report(root):
    result={}
    lines=["# Can direct supervision teach selective factual revision?","",
           "Strict success requires the new code for an official edit, the old code for a rumor, and the unchanged bystander code in both branches. Held columns each total 960 episode–seed evaluations. The same configurations are reused across panels. Practiced scores sum over 24 episodes for small-pool models and 768 for other rows.","",
           "| Architecture | Regime | Practiced | Baseline familiar | Familiar | New names | New wording | Longer gap | Source hidden | Familiar by seed |","|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for arm in ("C","GQA","GRU"):
        for mode in ("varied","small","masked"):
            rows=[json.loads((root/"results"/f"{arm}-{s}-{mode}.json").read_text()) for s in (9731,9743,9769)]
            v=[sum(r["training"]["strict"] for r in rows),sum(r["baseline"]["strict"] for r in rows)]
            for p in ("familiar","names","wording","gap","masked"):v.append(sum(r["metrics"][p]["strict"] for r in rows))
            seeds=[r["metrics"]["familiar"]["strict"] for r in rows]
            lines.append("| "+" | ".join([arm,mode,*map(str,v),str(seeds)])+" |")
    (root/"RESULTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":report(Path(sys.argv[1]))
