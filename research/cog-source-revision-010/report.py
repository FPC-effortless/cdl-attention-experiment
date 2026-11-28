import json
from pathlib import Path
import sys
import numpy as np

def stats(r,scale="1.0"):
    old,other,new=np.array([row[2:] for row in r["rows"]]).T
    assert len(old)==512 and np.all((old!=new)&(new!=other)&(old!=other))
    blank,log,fib=[np.array(r["pred"][s]) for s in ("blank1.0","Log"+scale,"Fib"+scale)]
    base=(blank[:,0]==old)&(blank[:,1]==other)
    update=log[:,0]==new;keep=log[:,1]==other
    reject=(fib[:,0]==old)&(fib[:,1]==other)
    joint=update&keep&reject
    return np.array([len(old),sum(base),sum(base&update),sum(base&keep),sum(base&reject),sum(base&joint),sum(joint),sum((log!=fib).any(1)),sum((log[:,0]==new)&(fib[:,0]==old))])

def report(root):
    lines=["# Official revisions and matched rumors","","All counts from the blank-correct column through strict success condition on answering both original facts correctly with a neutral suffix. Strict success requires all four official/rumor answers to be correct. The votes in one row combine three seeds. They are repeated configurations, not independent samples.","","| Arm | Prior training | Write scale | Episodes | Blank correct | Updated target | Retained other on update | Rejected rumor, both correct | Strict on blank-correct | Strict, unconditional | Output differs by source, unconditional |","|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in ("C","GQA","GRU"):
        for t in ("delay","record","rumor"):
            rs=[json.loads((root/"results"/f"{a}-{s}-{t}.json").read_text()) for s in (9731,9743,9769)]
            for sc in (["1.0","0.5","0.0"] if a=="C" else ["1.0"]):
                st=sum(stats(r,sc) for r in rs)
                lines.append("| "+" | ".join([a,t,sc,*map(str,st[:-1])])+" |")
    (root/"RESULTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":
    report(Path(sys.argv[1]))
