"""Measure CPU training throughput for scheduling only, not scientific results."""
import torch, time, json, statistics
from model import fit, Model,SCHEDULES
from torch.nn.functional import cross_entropy
from pathlib import Path
torch.set_num_threads(2); rows=[]
for arm in SCHEDULES:
 torch.manual_seed(17); c,n=fit(1700000,96,arm);m=Model(c); opt=torch.optim.AdamW(m.parameters(),lr=.0003); x=torch.randint(0,c.vocab,(8,256));y=torch.randint(0,c.vocab,(8,256));ts=[]
 for i in range(3):
  t=time.perf_counter();opt.zero_grad(set_to_none=True);ell=cross_entropy(m(x).flatten(0,1),y.flatten());ell.backward();opt.step();ts.append(time.perf_counter()-t)
 r=dict(arm=arm,params=n,seq=256,batch=8,median_seconds=statistics.median(ts[1:]),tokens_per_second=2048/statistics.median(ts[1:]),times=ts);print(r,flush=True);rows.append(r)
Path('cpu_calibration.json').write_text(json.dumps(rows,indent=2)+'\n')
