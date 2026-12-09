"""Untrained systems screen, explicitly not scientific quality evidence."""
import argparse
import json
import statistics
import time
import torch
from structure import build, parent

p=argparse.ArgumentParser()
p.add_argument('--device',default='cpu',choices=['cpu','cuda'])
p.add_argument('--compile',action='store_true')
p.add_argument('--output',required=True)
a=p.parse_args()
if a.device=='cuda' and not torch.cuda.is_available():
    raise RuntimeError('CUDA requested but unavailable')
torch.set_num_threads(2)
def sync():
    if a.device=='cuda': torch.cuda.synchronize()
def tensors(s):
    if isinstance(s,torch.Tensor): return [s]
    if isinstance(s,(list,tuple)): return sum((tensors(x) for x in s),[])
    return []
def timing(fn):
    for _ in range(2): fn()
    vals=[]
    for _ in range(7):
        sync();start=time.perf_counter();fn();sync();vals.append((time.perf_counter()-start)*1000)
    return {'raw_ms':vals,'median_ms':statistics.median(vals)}
rows=[]
with torch.no_grad():
    for mode in ('native','zero','rotation','anisotropic'):
        model=build(mode).eval().to(a.device)
        if mode in ('rotation','anisotropic'):
            for b in model.blocks: b.angle_gain.fill_(.1)
        params=parent.count(model)
        active=sum(p.numel() for p in model.parameters() if p.requires_grad)
        if a.compile: model=torch.compile(model)
        for length in (128,1024):
            x=torch.zeros(1,length,dtype=torch.long,device=a.device)
            _,s=model(x,carry=True)
            if a.device=='cuda': torch.cuda.reset_peak_memory_stats()
            pre=timing(lambda:model(x,carry=True))
            dec=timing(lambda:model(x[:,:1],state=s,carry=True))
            ts=tensors(s)
            rows.append({'mode':mode,'context':length,'stored_parameters':params,'trainable_parameters':active,
                         'state_elements':sum(t.numel() for t in ts),
                         'state_logical_bytes':sum(t.numel()*t.element_size() for t in ts),
                         'state_storage_bytes':sum({t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for t in ts}.values()),
                         'prefill':pre,'decode':dec,
                         'peak_cuda_bytes':torch.cuda.max_memory_allocated() if a.device=='cuda' else None})
        del model
report={'scope':'untrained engineering screen; fixed order; no quality or GPU claim',
        'torch':torch.__version__,'device':a.device,'compiled':a.compile,'threads':2,'rows':rows}
with open(a.output,'w') as f:json.dump(report,f,indent=2)
print(json.dumps(report,indent=2))
