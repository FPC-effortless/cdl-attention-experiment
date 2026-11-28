"""Build the Markdown results from verified raw outputs."""
import json
import statistics
import sys
from pathlib import Path

def load(p):
    return json.loads(p.read_text())

def report(root):
    s=["# Reversal loss results","","Counts sum over four fits. Each fit uses the same held panels. BPB and single-answer scores are four-seed means.","",
       "| Model | Loss | Seen symbol /1,024 | Seen English /1,024 | Held symbol /768 | Held English /768 | Held symbolic singles | Held English singles | BPB |",
       "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    panels=[]; margins=[]
    for arm in ("C","GQA","GRU"):
        for weight in (0,1):
            rows=[load(root/"results"/f"{arm}-{seed}-{weight}.json") for seed in (9731,9743,9769,9791)]
            name="CE + reversal" if weight else "CE"
            counts=[str(sum(r[split][domain]["grids"] for r in rows)) for split in ("train","held") for domain in ("symbol","english")]
            singles=[f"{statistics.mean(r['held'][d]['single'] for r in rows):.1%}" for d in ("symbol","english")]
            s.append("| "+" | ".join([arm,name,*counts,*singles,f"{statistics.mean(r['bpb'] for r in rows):.3f}"])+" |")
            panels.append("| "+" | ".join([arm,name]+[str(sum(r["transfer"][p]["both_correct"] for r in rows)) for p in ("balanced_query_swap","balanced_new_names","balanced_new_phrasing","balanced_new_names_and_phrasing")])+" |")
            margins.append("| "+" | ".join([arm,name]+[f"{statistics.mean(r[k][d]['mean_margin'] for r in rows):.5f}" for k in ("train","held") for d in ("symbol","english")])+" |")
    s+=["","## Transfer","","Both answers correct out of 256 model–world evaluations.","","| Model | Loss | Query swap | New names | New phrasing | Both new |","|---|---|---:|---:|---:|---:|",*panels,
        "","## Signed grid margins","","Positive means the digit preference changes in the direction required by the facts and query.","","| Model | Loss | Seen symbolic | Seen English | Held symbolic | Held English |","|---|---|---:|---:|---:|---:|",*margins,
        "","## Repeated-exposure calibration","","Separate symbolic-only runs use one fixed eight-grid pool per seed, repeated for 256 updates without language replay. Both objectives have the same data and initialization within each seed. Values are counts of fully correct grids at the final update, ordered by seed.","","| Loss | Seen /8 per fit | Held /192 per fit |","|---|---|---|"]
    for w in (0,1):
        rows=[load(root/"calibration"/f"{seed}-{w}.json")["trajectory"][-1] for seed in (9731,9743,9769,9791)]
        s.append("| "+" | ".join(["CE + reversal" if w else "CE"]+[", ".join(str(r[k]["grids"]) for r in rows) for k in ("seen","held")])+" |")
    return "\n".join(s)
if __name__=="__main__":
    print(report(Path(sys.argv[1])))
