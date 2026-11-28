import json
from pathlib import Path
import sys

LEVELS=("one","neutral","two","gap","delay","record","rumor")
ARMS=("C","GQA","GRU")
SEEDS=(9731,9743,9769)

def main(root):
    lines=["# English acquisition results","","Each row sums three independent fits on the same protocol. Held and new-name panels reuse underlying configurations; counts are descriptive. See protocol for the one-record exception.","","| Panel | Model | Ever solved /24 | Terminal /24 | Held /192 | New names /192 | Held single | Terminal by seed | Held by seed |","|---|---|---:|---:|---:|---:|---:|---|---|"]
    for level in LEVELS:
        for arm in ARMS:
            rows=[json.loads((root/"results"/f"{arm}-{s}-{level}.json").read_text()) for s in SEEDS]
            ever=0
            for r in rows:
                ever+=len({(step%4,j) for step,e in enumerate(r["events"]) for j,v in enumerate(e) if v})
            counts=[[r[k]["correct"] for r in rows] for k in ("train","held","new_names")]
            means=sum(r["held"]["single"] for r in rows)/len(rows)
            lines.append(f"| {level} | {arm} | {ever} | {sum(counts[0])} | {sum(counts[1])} | {sum(counts[2])} | {means:.1%} | {counts[0]} | {counts[1]} |")
    (root/"RESULTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":
    main(Path(sys.argv[1]))
