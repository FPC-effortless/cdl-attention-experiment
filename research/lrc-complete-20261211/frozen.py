import sys,json,time,statistics,platform,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
from experiments.lrc_route_repair.run import load_model,infer,summarize
from lrc_vb001_comparison.source import study as vb
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
torch.set_num_threads(1)
import os
CHECK=Path(os.environ.get('LRC_CHECKPOINT_DIR','/workspace/scratch/54e4f53ed512/restored/LRC_ROUTE_REPAIR_002/confirmation'))

def prepare(m,r):
 v,k=m.router.write(r); c=(k@m.router.codebook.T).argmax(-1); B,N=c.shape; C=len(m.router.codebook); K=m.capacity
 table=torch.full((B,C,K),N,dtype=torch.long); sizes=F.one_hot(c,C).sum(1)
 order=c.argsort(dim=-1,stable=True); sorted_codes=c.gather(1,order)
 starts=sizes.cumsum(-1)-sizes
 rank=torch.arange(N)[None,:]-starts.gather(1,sorted_codes)
 valid=(rank<K)&(sizes.gather(1,sorted_codes)<=K)
 rows=torch.arange(B)[:,None].expand(B,N)
 table[rows[valid],sorted_codes[valid],rank[valid]]=order[valid]
 return F.pad(v,(0,0,0,1)),F.pad(k,(0,0,0,1)),table,sizes

def query(m,mem,q):
 v,k,table,sizes=mem;B,N,_=v.shape;N-=1;rows=torch.arange(B);s,key=m.router.query_first(q);live=torch.ones(B,dtype=torch.bool);selected=[];candidates=[]
 for hop in range(2):
  codes=(key@m.router.codebook.T).argsort(dim=-1,descending=True,stable=True)[:,:m.probe_count]
  ids=table[rows[:,None],codes].flatten(1);valid=(ids<N)&live[:,None]
  scores=(k[rows[:,None],ids]*key[:,None]).sum(-1).masked_fill(~valid,-torch.inf)
  best=scores.max(-1).values;unique=(scores==best[:,None]).sum(-1)==1
  ix=ids.gather(1,scores.argmax(-1)[:,None]).squeeze(1)
  live=live&valid.any(-1)&unique; ix=torch.where(live,ix,N)
  selected.append(torch.where(live,ix,-1));candidates.append(torch.where(valid,ids,-1))
  value=v[rows,ix]
  if hop==0:key=m.router.query_second(s,value)
 return m.answer(value),torch.stack(selected,1),torch.stack(candidates,1)

def mp(m,r):
 v=m.encoder(r)+m.time(torch.arange(r.shape[1]));return [(k(v),val(v)) for k,val in zip(m.keys,m.values)]
def mq(m,mem,q):
 s=m.encoder(q)
 for (k,v),u,norm in zip(mem,m.updates,m.norms):
  w=torch.einsum('bd,bnd->bn',s,k)/(s.shape[-1]**.5);s=norm(u(s)+(w.softmax(-1)[...,None]*v).sum(1))
 return m.head(s)
def bench(fn):
 for _ in range(10):fn()
 times=[]
 for _ in range(51):
  t=time.perf_counter_ns();fn();times.append((time.perf_counter_ns()-t)/1e6)
 return {'median_ms':statistics.median(times),'p95_ms':sorted(times)[48],'raw_ms':times}

@torch.inference_mode()
def main():
 result={'scope':'Frozen trained original 16-record task; NOT natural-language qualification','torch':str(torch.__version__),'platform':platform.platform(),'threads':1,'cpu':Path('/proc/cpuinfo').read_text().split('model name')[1].split('\n')[0],'seeds':[]}
 for seed in (901,902,903):
  m=load_model(CHECK,'repair',seed);n=load_model(CHECK,'memnet',seed);row={'seed':seed,'panels':{},'timings':{}}
  for held in (False,True):
   data=vb.dataset(126110+(1 if held else 0),2500,held);ref=infer(m,'repair',data);base=infer(n,'memnet',data);coverage=[];exact=0;maxerr=0.
   for i in range(0,len(data['answer']),64):
    r=data['records'][i:i+64];q=data['query'][i:i+64];o,ix,ids=query(m,prepare(m,r),q)
    old=m(r,q);exact+=int(ix.eq(old.selected).all(-1).sum());maxerr=max(maxerr,float((o-old.logits).abs().max()));coverage.append(ids.eq(data['support'][i:i+64,:,None]).any(-1))
   cov=torch.cat(coverage);row['panels'][str(held)]={'n':len(data['answer']),'lrc':summarize(ref,data),'memnet':summarize(base,data),'candidate_both':float(cov.all(-1).float().mean()),'candidate_hops':cov.float().mean(0).tolist(),'fast_selected_exact':exact,'max_logit_difference':maxerr,'data_sha256':vb.digest_data(data)}
   assert exact==len(data['answer']) and maxerr<1e-5
  for b in (1,8,32,128):
   r=data['records'][:b];q=data['query'][:b];p=prepare(m,r);p0=m.prepare_memory(r);pn=mp(n,r)
   assert torch.allclose(mq(n,pn,q),n(r,q)[0],atol=1e-5)
   funcs={'lrc_original_complete':lambda:m(r,q),'lrc_fast_complete':lambda:query(m,prepare(m,r),q),'lrc_original_prepared':lambda:m.query_memory(p0,q),'lrc_fast_prepared':lambda:query(m,p,q),'lrc_fast_prepare':lambda:prepare(m,r),'memnet_complete':lambda:n(r,q),'memnet_prepare':lambda:mp(n,r),'memnet_prepared':lambda:mq(n,pn,q)}
   row['timings'][str(b)]={name:bench(fn) for name,fn in funcs.items()}
  result['seeds'].append(row);(OUT/'frozen.json').write_text(json.dumps(result,indent=2));print(json.dumps({'seed':seed,'panels':row['panels'],'batch1':{k:v['median_ms'] for k,v in row['timings']['1'].items()}}),flush=True)
if __name__=='__main__':main()
