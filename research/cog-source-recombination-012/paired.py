"""Compare exposure to the same exact item and measure consistency across aliases."""
import json
import sys
from pathlib import Path
import numpy as np
from recombine import data,format_episode,parity

def summary(root):
    output={}
    for a in ("C","GQA","GRU"):
        counts={k:0 for k in ("both","seen_only","withheld_only","neither","all_seen","also_all_withheld","withheld_families_total","seen_families_total")}
        for seed in (9731,9743,9769):
            _,ws=data(seed)
            y=np.array([[v-48 for _,v in format_episode(w,f)] for w in ws for f in range(4)]).reshape(len(ws),4,4)
            mask=np.array([[parity(w,f)==0 for f in range(4)] for w in ws])
            values=[]
            for fold,seen in (("even",mask),("odd",~mask)):
                r=json.loads((root/"results"/f"{a}-{seed}-{fold}.json").read_text())
                pred=np.array(r["fresh_facts"]).reshape(y.shape);ok=(pred==y).all(2)
                ok_seen=(ok|~seen).all(1)
                counts["all_seen"]+=int(ok_seen.sum())
                counts["also_all_withheld"]+=int((ok_seen&(ok|seen).all(1)).sum())
                counts["withheld_families_total"]+=int(ok[~seen].sum())
                counts["seen_families_total"]+=int(ok[seen].sum())
                values.append(ok)
            practiced=np.where(mask,values[0],values[1])
            novel=np.where(mask,values[1],values[0])
            for k,z in (("both",practiced&novel),("seen_only",practiced&~novel),("withheld_only",~practiced&novel),("neither",~practiced&~novel)):
                counts[k]+=int(z.sum())
        output[a]=counts
    (root/"paired.json").write_text(json.dumps(output,indent=2))
if __name__=="__main__":summary(Path(sys.argv[1]))
