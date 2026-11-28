"""Summarize whether swapping a state component transfers the donor source decision."""
from pathlib import Path
import json
import sys

def main(root):
    route=json.loads((root/"route.json").read_text())
    lines=["# Source-state interventions","",
           "On episodes correct under both sources, swap one history-state component between official and rumor branches, then ask the original questions. Count a transfer only if the target adopts the donor answer and the bystander remains correct in both directions.","",
           "| COG checkpoint | Native strict | Background layer 1 | Background layer 2 | Both background | Both fast | Protected | Slow | Entire state |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label,r in sorted(route.items()):
        rows=[e for e in r["rows"] if e["p"]["0/native"]+e["p"]["1/native"]==e["y"]]
        cells=[]
        for part in ("background0","background1","background","fast","protected","slow","whole"):
            n=sum(e["p"]["0/"+part]==e["y"][2:] and e["p"]["1/"+part]==e["y"][:2] for e in rows)
            cells.append(n)
        assert cells[-1]==len(rows)
        lines.append("| "+" | ".join([label,str(len(rows)),*map(str,cells)])+" |")
    (root/"SWAPS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":main(Path(sys.argv[1]))
