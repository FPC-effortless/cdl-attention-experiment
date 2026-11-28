"""Length-matched secondary tests for source wording and source-to-value distance."""
import json
from pathlib import Path
import sys
from fit import build_model, design, ids, render, torch

def variants(w,panel):
    rows=render(w,"familiar");result=[]
    for i,(text,value) in enumerate(rows):
        prefix,question=text.split(" What code for ")
        base,suffix=prefix.rsplit(". ",1)
        if panel=="short_synonyms":suffix=("Doc" if i<2 else "Lie")+suffix[3:]
        elif panel=="padding_before":suffix=" "*16+suffix
        else:raise ValueError(panel)
        result.append((base+". "+suffix+" What code for "+question,value))
    return result

@torch.inference_mode()
def evaluate(m,worlds,panel):
    count=0
    for start in range(0,len(worlds),8):
        cells=sum((variants(w,panel) for w in worlds[start:start+8]),[])
        x=ids([t for t,_ in cells]);y=torch.tensor([v for _,v in cells])
        count+=int((m(x)[:,-1].argmax(-1)==y).reshape(-1,4).all(1).sum())
    return count
if __name__=="__main__":
    torch.set_num_threads(1);root=Path(sys.argv[1]);out={}
    for path in sorted((root/"weights").glob("*.pt")):
        arm,s,_=path.stem.split("-");s=int(s);m=build_model(arm,s);m.load_state_dict(torch.load(path,weights_only=True));m.eval()
        _,worlds=design(s)
        out[path.stem]={p:evaluate(m,worlds,p) for p in ("short_synonyms","padding_before")}
    (root/"transfer.json").write_text(json.dumps(out,indent=2))
