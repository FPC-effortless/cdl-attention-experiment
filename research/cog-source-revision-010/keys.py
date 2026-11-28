"""Factorial similarity of digit-time write keys, holding name or digit constant."""
from pathlib import Path
import json
import itertools
import sys
from measure import torch, np, NAMES, ids, build_model, geometry

@torch.inference_mode()
def test(model):
    grid=list(itertools.product(("Log","Fib"),NAMES,range(4)))
    text=[f"{s}: {n}:{v}" for s,n,v in grid]
    k,_,val,rate,_=geometry(model,ids(text),None)
    key=k[:,-1].reshape(2,4,4,-1);payload=val[:,-1].reshape(2,4,4,-1)
    write=rate[:,-1].reshape(2,4,4)
    off=lambda a:a[~torch.eye(4,dtype=torch.bool)]
    byname=[off(key[0,:,v]@key[0,:,v].T) for v in range(4)]
    bydigit=[off(key[0,n]@key[0,n].T) for n in range(4)]
    mixed=[(key[0,i,v]*key[0,j,w]).sum() for i,j in itertools.permutations(range(4),2) for v,w in itertools.permutations(range(4),2)]
    return dict(mean_cos_change_name=float(torch.cat(byname).mean()),mean_cos_change_digit=float(torch.cat(bydigit).mean()),mean_cos_change_both=float(torch.stack(mixed).mean()),source_key_max=float((key[0]-key[1]).abs().max()),source_payload_max=float((payload[0]-payload[1]).abs().max()),source_rate_max=float((write[0]-write[1]).abs().max()),rate_min=float(write.min()),rate_max=float(write.max()))
if __name__=="__main__":
    weights,out=sys.argv[1:];result={};torch.set_num_threads(1)
    for p in sorted(Path(weights).glob('C-*.pt')):
        _,s,_=p.stem.split("-");m=build_model("C",int(s));m.load_state_dict(torch.load(p,weights_only=True));m.eval()
        result[p.stem]=test(m)
    Path(out).write_text(json.dumps(result,indent=2))
