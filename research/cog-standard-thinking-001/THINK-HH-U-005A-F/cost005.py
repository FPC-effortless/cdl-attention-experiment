import json,time,statistics,random
from pathlib import Path
import numpy as np,torch
import run as a,confirm005 as co
P=a.P
@torch.inference_mode()
def main():
 torch.set_num_threads(1);rng=random.Random(52);res=[]
 arms=[('c_runs','delta'),('c_runs','factor_delta'),('c_runs','ridge'),('c_runs','factor_ridge'),('d_runs','ce'),('d_control_runs','attention'),('d_control_runs','attn_recency')]
 mods={(f,k):co.load_endpoint(f,k,5101)[0] for f,k in arms}
 def statebytes(M):return sum(t.numel()*t.element_size() for t in M) if isinstance(M,tuple) else M.numel()*M.element_size()
 for load in (2,8,16,24):
  d=a.load(P/'confirm_tapes'/f'familiar-s0-{load}.npz');x,q=d['x'][:1],d['q'][:1];tim={key:[] for key in arms};state={}
  for key in arms:
   m=mods[key];state[key]=statebytes(m.acquire(x));
   for _ in range(5):m(x,q)
  for _ in range(40):
   order=arms.copy();rng.shuffle(order)
   for key in order:
    st=time.process_time_ns();mods[key](x,q);tim[key].append((time.process_time_ns()-st)/1e6)
  for key in arms:res.append({'folder':key[0],'arm':key[1],'seed':5101,'load':load,'prefix_bytes':x.size(1),'state_payload_bytes':state[key],'median_process_cpu_ms':statistics.median(tim[key]),'raw_ms':tim[key]})
 (P/'COST.json').write_text(json.dumps(res,indent=2));print('cost',[(r['arm'],r['load'],r['state_payload_bytes'],round(r['median_process_cpu_ms'],3)) for r in res],flush=True)
if __name__=='__main__':main()
