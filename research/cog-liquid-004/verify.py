import argparse, hashlib,json,statistics,time,platform
from pathlib import Path
import numpy as np,torch
import model,reference

def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for x in iter(lambda:f.read(1<<20),b''):h.update(x)
 return h.hexdigest()
def tensors(s):
 if isinstance(s,torch.Tensor):yield s
 elif isinstance(s,(list,tuple)):
  for x in s:yield from tensors(x)
def stats(s):
 ts=list(tensors(s)); storage={x.untyped_storage().data_ptr():x.untyped_storage().nbytes() for x in ts};return sum(x.numel()*x.element_size() for x in ts),sum(storage.values())
def check(a,b):
 if isinstance(a,torch.Tensor):torch.testing.assert_close(a,b,rtol=0,atol=0)
 elif isinstance(a,(list,tuple)):
  assert len(a)==len(b)
  for x,y in zip(a,b):check(x,y)
 else:assert a==b

def main():
 p=argparse.ArgumentParser();p.add_argument('--size',type=int,required=True);p.add_argument('--arms',required=True);p.add_argument('--context',type=int,required=True);p.add_argument('--batch',type=int,default=1);p.add_argument('--repeats',type=int,default=3);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 torch.set_num_threads(2);torch.set_num_interop_threads(1);manifest=json.loads((a.data/'manifest.json').read_text());assert digest(a.data/'valid.bin')==manifest['streams']['valid']['token_sha256'];v=np.memmap(a.data/'valid.bin',mode='r',dtype='<u2');assert len(v)>=a.batch*(a.context+16);x=torch.from_numpy(np.array(v[:a.batch*(a.context+16)],dtype=np.int64)).view(a.batch,-1)
 a.out.write_text(json.dumps({'meta':dict(torch=str(torch.__version__),platform=platform.platform(),threads=2,seed=17,weights='random initialized; identical in each pair',valid_sha256=digest(a.data/'valid.bin'),model_sha256=digest(Path(__file__).with_name('model.py')),reference_sha256=digest(Path(__file__).with_name('reference.py')),chunk_schedule=[173,256,31,512],decode_tokens=12,repeats=a.repeats)})+'\n')
 for arm in a.arms.split(','):
  torch.manual_seed(17);c,n=reference.fit(a.size,reference.SIZES[a.size],arm);base=reference.Model(c).eval();patched=model.Model(c).eval();patched.load_state_dict(base.state_dict(),strict=True);assert model.count(patched)==n
  with torch.inference_mode():
   states=[None,None];m=[base,patched];prefill=[0.,0.];pos=0;j=0;max_err=0.;max_excess=[0,0];chunks=[173,256,31,512]
   for net in m:net(x[:,:8])
   while pos<a.context:
    end=min(a.context,pos+chunks[j%len(chunks)]);logits=[None,None]
    for i in (range(2) if j%2==0 else (1,0)):
     t=time.perf_counter();logits[i],states[i]=m[i](x[:,pos:end],states[i],carry=True);prefill[i]+=time.perf_counter()-t
     assert torch.isfinite(logits[i]).all();l,b=stats(states[i]);max_excess[i]=max(max_excess[i],b-l)
    err=(logits[0]-logits[1]).abs().max().item();max_err=max(max_err,err);check(*logits);check(*states);pos=end;j+=1
   raw=stats(states[0]);new=stats(states[1]);assert new[0]==new[1]==raw[0];assert max_excess[1]==0
   decode=[[],[]]
   for rep in range(a.repeats):
    final=[None,None]
    for i in (range(2) if rep%2==0 else (1,0)):
     s=states[i];t=time.perf_counter()
     for k in range(12):z,s=m[i](x[:,a.context+k:a.context+k+1],s,carry=True)
     decode[i].append(1000*(time.perf_counter()-t)/12);final[i]=(z,s)
    check(*final)
   row=dict(size=a.size,arm=arm,params=n,context=a.context,batch=a.batch,prefill_chunks=j,baseline_logical_bytes=raw[0],baseline_backing_bytes=raw[1],patched_backing_bytes=new[1],max_excess_bytes=max_excess,max_logit_error=max_err,decode_parity=True,prefill_seconds=prefill,decode_ms=decode,decode_median_ms=[statistics.median(i) for i in decode])
   with a.out.open('a') as f:f.write(json.dumps(row)+'\n')
   print(json.dumps(row),flush=True)
  del base,patched,m,states,logits,final,z,s
if __name__=='__main__':main()
