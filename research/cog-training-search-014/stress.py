"""Frozen held-grid workload shifts and parameter rollback on selected COG models."""
import json,sys,os
from pathlib import Path
import numpy as np
import torch
from search import HERE,PARENT,WEIGHTS,SEEDS,split,parity,format_episode,forward,build_model
from recombine import FAMILIES,NAMES

def panel(seed,condition):
    _,(_,worlds)=split(seed)
    rows=[]
    for w in worlds:
        for f in range(4):
            if parity(w,f)!=1: continue
            missing=[q for q in range(4) if q not in w[:2]]
            cells=[]
            for j,(s,y) in enumerate(format_episode(w,f)):
                if condition.startswith(("delay","load","neutral")):
                    count=int(condition[-1]);addition=""
                    for k in range(count):
                        record=f"Log: {NAMES[missing[k]]}:{(w[2]+k+1)%4}. "
                        addition+=record if condition.startswith("load") else "Nul: ---:-. " if condition.startswith("neutral") else " "*len(record)
                    s=s.replace("What code",addition+"What code")
                if condition=="names":
                    for a,b in zip(NAMES,("Ema","Fay","Gus","Hal")):s=s.replace(a,b)
                if condition=="aliases":
                    s=s.replace(FAMILIES[f][j//2]+":",("True","Fake")[j//2]+":")
                cells.append((s,y))
            rows.append(cells)
    return rows

@torch.inference_mode()
def measure(m,rows):
    m.eval();correct=[]
    for i in range(0,len(rows),16):
        group=rows[i:i+16];z,y=forward(m,sum(group,[]));correct.extend((z.argmax(1)==y).reshape(-1,4).all(1).int().tolist())
    return correct
def group(n):
    if ".local." in n:return "local"
    if ".sides." in n:return "side"
    if any(k in n for k in (".address.",".payload.",".write.","payload_map","payload_probe")):return "write"
    if ".readaddr." in n:return "read_address"
    if any(k in n for k in (".direct.",".combine.",".out.")):return "combine"
    if ".blocks." in n:return "block_other"
    return "emb_norm"
def test(seed):
    m=build_model("C",seed);base=torch.load(PARENT/"weights"/f"C-{seed}-even.pt",weights_only=True)
    h=os.environ.get("COG_HORIZON")
    filename=f"curve-selected-{seed}-{h}.pt" if h else f"audit-1-C-{seed}.pt"
    updated=torch.load(WEIGHTS/filename,weights_only=True)
    original=panel(seed,"normal");out={}
    for label,weights in (("parent",base),("selected",updated)):
        m.load_state_dict(weights)
        out[label]={k:measure(m,panel(seed,k)) for k in ("normal","delay1","neutral1","load1","delay2","neutral2","load2","names","aliases")}
    out["rollback"]={}
    for g in sorted(set(map(group,updated))):
        m.load_state_dict({n:base[n] if group(n)==g else v for n,v in updated.items()})
        out["rollback"][g]=measure(m,original)
    if not h: assert out["selected"]["normal"]==json.loads((HERE/"out"/f"audit-1-C-{seed}.json").read_text())["strict_flags"]
    return out
if __name__=="__main__":
    torch.set_num_threads(1)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as ex:results=list(ex.map(test,SEEDS))
    (HERE/("stress_final.json" if os.environ.get("COG_HORIZON") else "stress.json")).write_text(json.dumps(dict(zip(SEEDS,results)),separators=(",",":")))
