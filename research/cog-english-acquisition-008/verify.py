"""Verify input differences, target truth, measurement coverage and pairing."""
import hashlib
import json
import re
from pathlib import Path
import sys
from curve import LEVELS, NAMES, NOVEL, pools, render

def check(root,done):
    for seed in (9731,9743,9769):
        train,held=pools(seed)
        assert len(train)==8 and len(held)==64
        for l in LEVELS:
            rows=[render(w,l,NAMES) for w in train]
            for w in train+held:
                examples=render(w,l,NAMES)
                for text,label in examples:
                    question=text.split("What code for ")[1][:-1]
                    facts=dict(re.findall(r"Log: *(\w+): *(\d)\.",text))
                    assert facts[question]==chr(label)
                if l not in ("one","neutral"):
                    assert examples[0][0].split("What")[0]==examples[1][0].split("What")[0]
                if l=="neutral":
                    assert len(examples[0][0])==len(render(w,"two",NAMES)[0][0])
                if l=="gap":
                    reference=render(w,"two",NAMES)
                    for (s,y),(t,v) in zip(examples,reference):
                        assert s.replace(" ","")==t.replace(" ","") and len(s)==len(t) and y==v
                if l in ("delay","record","rumor"):
                    assert len(examples[0][0])==len(render(w,"delay",NAMES)[0][0])
            if done:
                for arm in ("C","GQA","GRU"):
                    d=json.loads((root/"results"/f"{arm}-{seed}-{l}.json").read_text())
                    assert (d["arm"],d["seed"],d["level"])==(arm,seed,l)
                    assert d["training_sha"]==hashlib.sha256(repr(rows).encode()).hexdigest()
                    assert len(d["events"])==256 and all(len(x)==2 for x in d["events"])
                    assert d["new_names"]["reused_prompts"]==0
                    if l not in ("one","neutral"):assert d["held"]["reused_prompts"]==0
    print("Truth labels, paired formats and schedule checked"+("; all 63 outputs verified." if done else "."))
if __name__=="__main__":
    check(Path(sys.argv[1]),"--done" in sys.argv)
