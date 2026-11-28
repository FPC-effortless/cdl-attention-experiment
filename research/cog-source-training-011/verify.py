"""Independent label reconstruction, overlap and native model result checks."""
import hashlib
import json
import re
from pathlib import Path
import sys

from fit import design, render

def verify(root,parent,complete):
    for s in (9731,9743,9769):
        train,held=design(s);assert (len(train),len(held))==(256,320)
        used={t for w in train for t,_ in render(w,"familiar")}
        for p in ("familiar","names","wording","gap","masked"):
            for w in held:
                rows=render(w,p)
                assert all(t not in used for t,_ in rows)
                assert rows[0][1]!=rows[2][1] and rows[1][1]==rows[3][1]
                for t,y in rows:
                    history,question=t.split("What code for ")
                    fields=re.findall(r"(Log|Fib|Record|Gossip|Tag): +(\w+):(\d)\. ",history)
                    assert len(fields)==3
                    if p=="masked":continue
                    facts={}
                    for source,name,digit in fields:
                        if source in ("Log","Record"):facts[name]=int(digit)
                    assert 48+facts[question[:-1]]==y
        if not complete:continue
        for mode in ("varied","small","masked"):
            hashes=set()
            for a in ("C","GQA","GRU"):
                r=json.loads((root/"results"/f"{a}-{s}-{mode}.json").read_text())
                hashes.add((r["training_sha"],r["order_sha"]))
                assert r["weights_sha"]==hashlib.sha256((root/"weights"/f"{a}-{s}-{mode}.pt").read_bytes()).hexdigest()
                assert r["parent_sha"]==json.loads((parent/f"{a}-{s}-delay.json").read_text())["sha256"]
                for key,v in r["metrics"].items():
                    labels=[[y-48 for _,y in render(w,key)] for w in held]
                    assert sum(x==y for x,y in zip(v["predictions"],labels))==v["strict"]
                assert r["metrics"]["masked"]["strict"]==0
                if a=="C":
                    route=json.loads((root/"route.json").read_text())[f"C-{s}-{mode}"]
                    assert [u["p"]["0/native"]+u["p"]["1/native"] for u in route["rows"]]==r["metrics"]["familiar"]["predictions"]
            assert len(hashes)==1
    print("Verified labels and held splits"+("; all 27 weight hashes, exposures, strict scores and native intervention controls agree." if complete else "."))
if __name__=="__main__":
    verify(Path(sys.argv[1]),Path(sys.argv[2]),"--done" in sys.argv)
