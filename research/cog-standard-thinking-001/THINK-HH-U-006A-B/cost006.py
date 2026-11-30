import json,random,time,statistics
import torch
from safetensors.torch import load_file
import bank006 as a
P=a.P
@torch.inference_mode()
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);rng=random.Random(6606);rows=[]
 for seed in a.SEEDS:
  mods={}
  for arm in a.ARMS:
   m,_=a.make(arm,seed);m.load_state_dict(load_file(str(P/'runs'/f'{arm}-{seed}'/'weights.safetensors')),strict=True);mods[arm]=m.eval()
  for load in (2,8,16,24):
   d=a.a.load(P/'tapes'/f'familiar-s0-{load}.npz');x,q=d['x'][:1],d['q'][:1];tim={k:[] for k in mods};state={}
   for k,m in mods.items():
    M=m.acquire(x);state[k]=sum(t.numel()*t.element_size() for t in M) if isinstance(M,tuple) else M.numel()*M.element_size()
    for _ in range(5):m(x,q)
   for _ in range(40):
    keys=list(mods);rng.shuffle(keys)
    for k in keys:
     st=time.process_time_ns();mods[k](x,q);tim[k].append((time.process_time_ns()-st)/1e6)
   for k in mods:rows.append(dict(seed=seed,arm=k,load=load,state_payload_bytes=state[k],prefix_bytes=x.shape[1],median_ms=statistics.median(tim[k]),raw_ms=tim[k]))
 (P/'COST.json').write_text(json.dumps(rows,indent=2))
 print('DONE',len(rows),'40 samples each')
if __name__=='__main__':main()
