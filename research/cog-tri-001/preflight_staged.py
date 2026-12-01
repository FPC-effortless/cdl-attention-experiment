import json,sys
from pathlib import Path
import torch
from model import config
from train import SCHEDULES,SEEDS
from train_staged import corpus,order,init,frontend_hash
root=Path(sys.argv[1]);corpus(root)
out={}
for a in SCHEDULES:
 c,n=config('1.7m',a);out[a]={'parameters':n,'ff':c.ff}
for s in SEEDS:
 x=order(root,s);assert x.shape==(8192,16)
 assert len(set(x.flatten().tolist()))==x.size
 assert len({frontend_hash(init(s,a)) for a in SCHEDULES})==1
print(json.dumps(out,indent=2))
