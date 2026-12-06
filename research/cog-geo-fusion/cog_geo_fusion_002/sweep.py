import json, copy
from pathlib import Path
import torch
from full_audit import timed,tensor_bytes
from fusion import FusedHH,GeoBus
from model import NativeLM

torch.set_num_threads(1);torch.manual_seed(17)
x=torch.tensor(list(Path('model.py').read_bytes()[:1024]))[None,:];base=NativeLM('HH').eval();bus=GeoBus();res=[]
with torch.no_grad():
    _,s=base(x,carry=True);res.append({'block':None,'prefill_1024':timed(base,x,reps=7),'decode':timed(base,x[:,:1],s,reps=25),'bytes':tensor_bytes(s)})
    for block in (16,32,64,128,256):
        b=copy.deepcopy(bus);b.block=block;m=FusedHH(copy.deepcopy(base),b).eval();y,s=m(x,carry=True);_,edge=m(x[:,:block-1],carry=True)
        r={'block':block,'prefill_1024':timed(m,x,reps=7),'decode_noncommit':timed(m,x[:,:1],s,reps=25),'decode_commit':timed(m,x[:,:1],edge,reps=25),'bytes':tensor_bytes(s)};res.append(r)
        print(json.dumps(r),flush=True)
Path('sweep_results.json').write_text(json.dumps({'scope':'untrained CPU, one seed, source text; not quality or GPU qualification','results':res},indent=2))
