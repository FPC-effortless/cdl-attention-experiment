import sys,json,time,statistics,random
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frozen import *
@torch.inference_mode()
def main():
 out={'scope':'isolated interleaved CPU timing, tokenized inputs; full call includes encoding and index; no training or tokenization','threads':1,'torch':str(torch.__version__),'rows':[]}
 for seed in (901,902,903):
  m=load_model(CHECK,'repair',seed);n=load_model(CHECK,'memnet',seed);data=vb.dataset(126112,32)
  for b in (1,8,32,128):
   r=data['records'][:b];q=data['query'][:b];p=prepare(m,r);p0=m.prepare_memory(r);pn=mp(n,r)
   fs={'lrc_original_complete':lambda:m(r,q),'lrc_fast_complete':lambda:query(m,prepare(m,r),q),'lrc_original_prepared':lambda:m.query_memory(p0,q),'lrc_fast_prepared':lambda:query(m,p,q),'lrc_fast_prepare':lambda:prepare(m,r),'memnet_complete':lambda:n(r,q),'memnet_prepare':lambda:mp(n,r),'memnet_prepared':lambda:mq(n,pn,q)}
   for f in fs.values():
    for _ in range(20):f()
   times={k:[] for k in fs};order=list(fs);rng=random.Random(seed+b)
   for block in range(101):
    rng.shuffle(order)
    for k in order:
     t=time.perf_counter_ns();fs[k]();times[k].append((time.perf_counter_ns()-t)/1e6)
   row={'seed':seed,'batch':b,'raw_ms':times,'median_ms':{k:statistics.median(v) for k,v in times.items()}}
   out['rows'].append(row);(OUT/'timing_isolated.json').write_text(json.dumps(out,indent=2));print(json.dumps({'seed':seed,'batch':b,'median_ms':row['median_ms']}),flush=True)
if __name__=='__main__':main()
