"""Independently validate reference cubes from prompts and exact practice orders."""
from collections import Counter
from pathlib import Path
import json
import re
import sys

def check(root):
    cubes_ref=None;seen=0
    for p in sorted((root/"results").glob("*.json")):
        r=json.loads(p.read_text())
        n={"consecutive":32,"spaced":4,"full_pass":1}[r["schedule"]]
        ids=[(e["d"],e["i"]) for e in r["events"]]
        expected=[]
        for _ in range(32//n):
            for i in range(4):
                expected.extend([(0,i),(1,i)]*n)
        assert ids==expected
        for e in r["events"]:
            assert len(e["before"])==len(e["after"])==2
        cubes=r["cubes"]
        prompts=[c["prompts"] for c in cubes]
        if cubes_ref is None:cubes_ref=prompts
        assert prompts==cubes_ref
        assert len({tuple(row) for row in prompts})==48
        for c in cubes:
            truth=[]
            for text in c["prompts"]:
                facts=dict(re.findall(r"!([a-d])([0-3])",text))
                truth.append(int(facts[text.split("#")[1][0]]))
            assert truth==c["truth"] and len(c["pred"])==8
        seen+=1
    assert seen==27
    print("Verified actual minibatch schedules, 27 complete runs and all finite-cube targets.")
if __name__=="__main__":
    check(Path(sys.argv[1]))
