"""Bounded, checksum-verified resume harness for the native COG slot-read study."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

PIN='fe1b3995d2a064f3c4076bc989049ae05718abeaf80b515e7d6a0254bdc9e8b2'
LAMBADA='f5b0f1e38fcdad6a1cd3a17bee4b6932a28cd9c5f463ada970c61de0f8679f2f'
PARQUET='dc06d2ead0fc40bd0845936d6b2375f00396d7baac92d8335707d6a68b3d25a9'
PANEL='e7497f0b2ac5cfc5f767b1637feb58e46ec67e6803ec7a2d76ffa9a68dd3f7c4'
BASE='https://raw.githubusercontent.com/FPC-effortless/cdl-attention-experiment/'
OLD='4220b57e751ea1d50d2a9e2bec2eedf76fd980b7/research/cog-lm-context-002-paired/'
PREF='7b773a956629f44cf0c5574582b3c3c86d33f115/research/cog-lm-prefix-001/'
SLOT='1d1c8d514bcce4185e01ee24804735c6abaeb6fb/research/cog-lm-slot-read-001/'
FILES={
 'train.py':(OLD,'cf50f7f03adc3b9392eb0b0f54128689601ef22a62fbd6049fc94fdde6748581'),
 'pack.py':(OLD,'e712a59677d905e7983be2ab8117617292eaabb316df60b324a79d7f5d88d08e'),
 'tri_parent.py':(OLD,'954590745aae2ed3f0305af002850b24b2f384256aa9c0d1ec09b4b2f686ce24'),
 'WIKITEXT_MANIFEST.json':(OLD,'805c55dd790cd5a64a497f740a2e9b95b2b77f117e2865f5dce613d863d1de1d'),
 'prefix.py':(PREF,'bdc9cf41cb967359a15f2b63fda60130d086ac19c2c4cbcd1fbd93327de14675'),
 'slot_read.py':(SLOT,'3346886bcf457785f37f8d0ef508ec984c174b0c573ab79d770c5de84a534487')}
HF='https://huggingface.co/datasets/cimec/lambada/resolve/refs%2Fconvert%2Fparquet/plain_text/validation/0000.parquet'
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fetch(url,p,h):
 if not p.exists():
  tmp=p.with_suffix('.download')
  with urllib.request.urlopen(url,timeout=120) as f,tmp.open('wb') as g:shutil.copyfileobj(f,g,2**20)
  if sha(tmp)!=h:raise ValueError(f'Download bytes did not match: {p.name}')
  tmp.replace(p)
 if sha(p)!=h:raise ValueError(f'Cached bytes did not match: {p.name}')
def trace(msg,*args):print(msg,*args,flush=True)
def atomic(p,b):
 p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix(p.suffix+'.pending')
 with tmp.open('wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
 tmp.replace(p)

def cached_blob(cache_dir,tag):
 # Separate namespace per phase and step so an interrupted write never replaces a verified older snapshot.
 import marimo
 wrapped=marimo.persistent_cache(save_path=str(cache_dir),method='pickle')(_capture)
 return wrapped(tag)

def _capture(tag):
 import os
 from pathlib import Path
 import hashlib
 input_file=os.environ.get('COG_CHECKPOINT_INPUT')
 if not input_file:raise FileNotFoundError(tag)
 b=Path(input_file).read_bytes()
 return hashlib.sha256(b).hexdigest(),b

def steps_for(total):return sorted(set([1,*range(40,total+1,40),total]),reverse=True)
def load_snapshot(cache,phase,meta,total):
 import torch
 for n in steps_for(total):
  p=cache/phase/str(n)
  if not p.exists():continue
  try: h,b=cached_blob(p,f'{phase}:{n}')
  except (FileNotFoundError,EOFError):continue
  if sha_bytes(b)!=h:raise ValueError('Persisted payload checksum mismatch')
  obj=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
  if obj['meta']!=meta or obj['step']!=n:raise ValueError('Checkpoint does not belong to this exact run')
  trace('SLOT_STEP_RESUMED',phase,n,h)
  return obj
 return None
def save_snapshot(cache,root,phase,step,meta,model,opt,records):
 import torch
 buf=io.BytesIO()
 torch.save(dict(meta=meta,step=step,model=model.state_dict(),optimizer=opt.state_dict(),
                 cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),records=records),buf)
 b=buf.getvalue()
 path=root/'snapshot.pending'
 atomic(path,b)
 os.environ['COG_CHECKPOINT_INPUT']=str(path)
 d=cache/phase/str(step)
 try:
  h,data=cached_blob(d,f'{phase}:{step}')
 finally:
  os.environ.pop('COG_CHECKPOINT_INPUT',None)
  path.unlink(missing_ok=True)
 assert sha_bytes(data)==h==sha_bytes(b)
 # Prune only directories created by this experiment; keep the preceding verified save.
 prev=sorted((int(p.name),p) for p in d.parent.iterdir() if p.is_dir() and p.name.isdigit())
 for _,p in prev[:-2]:shutil.rmtree(p)
 trace('SLOT_STEP_SAVED',phase,step,h,len(b))

def data_ready(root):
 import pyarrow.parquet as pq
 src=root/'source';src.mkdir(parents=True,exist_ok=True)
 for name,(sub,digest) in FILES.items():fetch(BASE+sub+name,src/name,digest)
 sys.path.insert(0,str(src))
 man=json.loads((src/'WIKITEXT_MANIFEST.json').read_text())
 public=root/'public';public.mkdir(exist_ok=True)
 packed=root/'packed'
 if not packed.exists():
  for n,rec in man['input_files'].items():fetch(rec['url'],public/n,rec['sha256'])
  transient=root/'packing.pending'
  if transient.exists():shutil.rmtree(transient)
  subprocess.run([sys.executable,str(src/'pack.py'),str(public),str(transient)],check=True)
  transient.replace(packed)
 assert all(sha(packed/(k+'.jsonl'))==man[k]['sha256'] for k in ('train','dev'))
 fetch(HF,public/'lambada-validation.parquet',PARQUET)
 texts=pq.read_table(public/'lambada-validation.parquet',columns=['text'])['text'].to_pylist()
 assert len(texts)==4869
 lines=('\n'.join(texts)+'\n').encode()
 assert sha_bytes(lines)==LAMBADA
 atomic(root/'lambada_dev.txt',lines)
 trace('SLOT_DURABLE_INPUTS_VERIFIED',man['train']['saved_articles'],man['dev']['saved_articles'],len(texts))
 return man

def run(root,cache):
 import numpy as np
 import torch
 from torch.nn import functional as F
 assert torch.cuda.is_available() and 'RTX PRO 6000' in torch.cuda.get_device_name()
 torch.set_float32_matmul_precision('high')
 torch.set_num_threads(2)
 man=data_ready(root)
 import train as parent
 import prefix
 from slot_read import add_slot_reader
 dev=parent.read_docs(root/'packed/dev.jsonl')
 train=parent.read_docs(root/'packed/train.jsonl')
 initial_bytes=None
 initial_hash=None
 chosen=None
 for phase in ('parent','native','local','history'):
  is_parent=phase=='parent';seed=9301 if is_parent else 9481
  steps,batch,length=(1200,8,512) if is_parent else (320,4,1024)
  directory=root/phase;directory.mkdir(exist_ok=True)
  pool=[v for v in train.values() if len(v)>length]
  rng=np.random.default_rng(seed)
  p=np.asarray([len(v)-length for v in pool],dtype=np.float64);p/=p.sum()
  idx=rng.choice(len(pool),size=(steps,batch),p=p)
  offsets=np.asarray([[rng.integers(len(pool[j])-length) for j in rr] for rr in idx])
  draw=sha_bytes(np.stack([idx,offsets]).astype('<i8').tobytes())
  torch.manual_seed(seed)
  model=parent.tri.build('17m','H'*12,9301)
  if not is_parent:
   model.load_state_dict(torch.load(io.BytesIO(initial_bytes),map_location='cpu',weights_only=True)['model'])
   if phase!='native':add_slot_reader(parent.tri,model,source=phase)
  init=parent.model_id(model)
  if is_parent:
   assert draw=='856f1268b130550e3e5fb11b3504ebb346235553bc9ed0ed658f1b569b981dca' and init=='d278e2469b2edf040a9f44bff80b9c1be9080b2367fdc14378b772ff8377b955'
  model=model.cuda().train()
  opt=torch.optim.AdamW(model.parameters(),lr=.001 if is_parent else 2e-4,betas=(.9,.95),weight_decay=.01,fused=True)
  meta=dict(phase=phase,seed=seed,steps=steps,batch=batch,length=length,draw=draw,initial=init,parent=initial_hash,
            params=parent.tri.count(model),torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
            runner_sha256=sha(Path(__file__)),train=man['train']['sha256'],dev=man['dev']['sha256'])
  trace('SLOT_PHASE_START',json.dumps(meta))
  prev=load_snapshot(cache,phase,meta,steps)
  done=0;records=[]
  if prev is not None:
   model.load_state_dict(prev['model']);opt.load_state_dict(prev['optimizer'])
   torch.set_rng_state(prev['cpu_rng']);torch.cuda.set_rng_state_all(prev['cuda_rng'])
   done=prev['step'];records=prev['records'];del prev
  start=time.monotonic()
  for i in range(done+1,steps+1):
   if is_parent:
    lr=.001*min(i/100,1.) if i<=100 else .001*(.1+.9*(1+math.cos(math.pi*(i-100)/(steps-100)))/2)
   else:
    lr=2e-4*min(1,i/30)*(.1+.9*(1+math.cos(math.pi*max(0,i-30)/(steps-30)))/2)
   opt.param_groups[0]['lr']=lr
   x=parent.byte_batch(pool,idx[i-1],offsets[i-1],length,'cuda')
   opt.zero_grad(set_to_none=True)
   z=model(x[:,:-1])
   loss=parent.ce(z,x[:,1:]) if is_parent else F.cross_entropy(z.flatten(0,1),x[:,1:].reshape(-1))
   loss.backward()
   grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
   opt.step()
   if i==1 or i%40==0 or i==steps:
    note=dict(arm=phase,step=i,loss=loss.item(),gradient=grad.item(),seconds=time.monotonic()-start)
    records.append(note)
    save_snapshot(cache,root,phase,i,meta,model,opt,records)
   del z,loss,x
  path=directory/'weights.pt'
  torch.save(dict(model=model.state_dict(),seed=seed,arm='native' if is_parent else phase,steps=steps),path)
  ck=sha(path)
  parent.dump(directory/'START.json',meta)
  atomic(directory/'TRACE.jsonl',(''.join(json.dumps(x)+'\n' for x in records)).encode())
  w=parent.evaluate(model,dev,'cuda')
  if is_parent:
   initial_bytes=path.read_bytes();initial_hash=ck
   trace('SLOT_PUBLIC_PARENT_READY',ck,'exact_archive' if ck==PIN else 'independently_rebuilt_shared_parent')
   chosen,panel=prefix.panel(root/'lambada_dev.txt',root/'packed/train.jsonl')
   assert panel['indices_sha256']==PANEL
   trace('SLOT_PUBLIC_PANEL_VERIFIED',len(chosen))
  else:
   scores=[dict(id=h,target_bytes=len(y),**prefix.score(model,p,y,'cuda')) for h,p,y,_ in chosen]
   metric={k:sum(x[k] for x in scores)/sum(x['target_bytes'] for x in scores)/math.log(2) for k in ('full','reset','carry')}
   metric['wiki']=sum(x['nll'] for x in w)/len(w)/math.log(2)
   result=dict(arm=phase,seed=seed,steps=steps,targets=steps*batch*length,draw_sha256=draw,params=meta['params'],
    checkpoint_sha256=ck,initial_checkpoint_sha256=initial_hash,panel_sha256=PANEL,metric=metric,prefix=scores,wiki=w)
   parent.dump(directory/'COMPLETE.json',result)
   trace('SLOT_READ_COMPLETE',phase,json.dumps(metric))
  del opt,model
 trace('SLOT_READ_PAIRED_COMPLETE')

if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('root',type=Path);parser.add_argument('cache',type=Path)
 a=parser.parse_args();a.root.mkdir(parents=True,exist_ok=True);run(a.root.resolve(),a.cache.resolve())
