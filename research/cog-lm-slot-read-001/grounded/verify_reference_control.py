"""Recalculate receipts and positive-control gate without loading model weights."""
from pathlib import Path
from collections import defaultdict
import json, random, statistics, hashlib, argparse
p=argparse.ArgumentParser()
p.add_argument("--boundary",action="store_true")
a=p.parse_args()

root=Path("boundary-control" if a.boundary else "redone-control")
model_weights={
    "gpt2":"248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707",
    "qwen":"88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342",
}
expected=json.loads(Path("replay-cog.json").read_text())["rows"]
conditions=("full","foil","local")
gates={}
for name,h in model_weights.items():
    x=json.loads((root/f"{name}.json").read_text()); rows=x["rows"]
    assert x["model"]==name and x["files"]["model.safetensors"]==h
    runner=("reference_recovery.py" if name=="qwen" else ("reference_boundary.py" if a.boundary else "reference_control.py"))
    assert x["script"]==hashlib.sha256(Path(runner).read_bytes()).hexdigest()
    assert len(rows)==x["n"]==len(expected)==146
    assert [(r["id"],r["article"]) for r in rows]==[(r["id"],r["article_id"]) for r in expected]
    if a.boundary:assert x["shifted"]==145 and x["prompt_mode"]=="word_boundary_aligned"
    if name=="qwen" and not a.boundary:assert x["shifted"]==0 and x["prompt_mode"]=="exact_prompt"
    result={k:sum(r["scores"][k]["exact"] for r in rows) for k in conditions}
    assert result==x["exact"]
    ints={}
    for key in ("foil","local"):
        groups=defaultdict(list)
        for r in rows:
            d=int(r["scores"]["full"]["exact"])-int(r["scores"][key]["exact"])
            groups[r["article"]].append(d)
        assert len(groups)==47
        boot=random.Random(9833); groups=list(groups.values())
        means=sorted(statistics.mean(v for group in boot.choices(groups,k=len(groups)) for v in group) for j in range(10000))
        ints[key]=(means[249],means[9749])
        assert list(ints[key])==x["cluster_95"][key]
    gate=result["full"]>=10 and (result["full"]-result["foil"])/len(rows)>=.05 and ints["foil"][0]>0
    assert gate==x["positive_control"]
    gates[name]=gate
    print(name,result,x["paired"],x["cluster_95"],gate)
if a.boundary:
    for name in ("cog","attention"):
        x=json.loads((root/f"{name}.json").read_text()); rows=x["rows"]
        assert x["model"]==name and x["shifted"]==145 and len(rows)==x["n"]==146
        assert [(r["id"],r["article"]) for r in rows]==[(r["id"],r["article_id"]) for r in expected]
        assert x["exact"]=={k:sum(r["scores"][k]["exact"] for r in rows) for k in conditions}
        print(name,x["exact"])
print("PANEL_GATE",any(gates.values()))
