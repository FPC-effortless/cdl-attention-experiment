import json,time,collections,sys,hashlib
from pathlib import Path
import numpy as np,torch
from safetensors.torch import load_file
import run as a, extend as b, refine as c, audit005 as au
P=a.P;SHA=a.SHA
FOLDERS=['tapes','extend_tapes','refine_tapes','invariance_tapes']
def canonical(raw):
 return tuple(sorted((8*(ord(k[0])-97)+ord(k[1])-97,v-65) for k,v in dict(au.parse(raw)).items()))
def prior():
 s=set();n=0
 for folder in FOLDERS:
  for f in (P/folder).glob('*.npz'):
   with np.load(f) as z:
    for k in ('x','cx','ax'):
     if k in z:
      s.update(canonical(x) for x in z[k]);n+=len(z[k])
 return s,n

def prepare():
 t=P/'confirm_tapes';t.mkdir(exist_ok=False);seen,n=prior();oldcount=len(seen);r=np.random.default_rng(552026)
 for domain in ('familiar','held'):
  for syntax in (0,1,2):
   for nload in (2,4,6,8,12,16) if syntax!=2 else (2,8):
    d=b.gen(r,nload,256,held=domain=='held',syntax=syntax,seen=seen,add=True);name=f'{domain}-s{syntax}-{nload}';np.savez_compressed(t/f'{name}.npz',**{k:v for k,v in d.items() if k!='worlds'})
 d=b.gen(r,24,256,syntax=0,seen=seen,add=True);np.savez_compressed(t/'familiar-s0-24.npz',**{k:v for k,v in d.items() if k!='worlds'})
 prior_set,_=prior();new=set();count=0
 for f in t.glob('*.npz'):
  with np.load(f) as z:
   for x,cx,q,y,cy in zip(z['x'],z['cx'],z['q'],z['y'],z['cy']):
    for xx,yy in ((x,y),(cx,cy)):
     rec=au.parse(xx);target,_=au.labels(rec,q);assert np.array_equal(yy,target);k=canonical(xx);assert k not in prior_set and k not in new,(f,k);new.add(k);count+=2
 files=[P/'confirm005.py',P/'CONFIRM_PROTOCOL.md',P/'audit005.py',*sorted(t.glob('*'))];(P/'CONFIRM_PREFIT.json').write_text(json.dumps({str(p.relative_to(P)):SHA(p) for p in files},indent=2));(P/'CONFIRM_SPLIT.json').write_text(json.dumps({'prior_actual_input_count':n,'prior_unique_final_tables':oldcount,'new_unique_final_tables':len(new),'new_answer_labels':count,'overlap':0,'panels':len(list(t.glob('*.npz')))},indent=2));print('prepared',len(new),count,n,oldcount,flush=True)

def load_endpoint(folder,arm,seed):
 d=P/folder/f'{arm}-{seed}';r=json.loads((d/'result.json').read_text());assert SHA(d/'weights.safetensors')==r['sha'] and SHA(d/'resume.pt')==r['resume_sha']
 if folder=='ext_runs':m,base=b.make(arm,seed);evalarm=arm
 elif folder=='c_runs':m,base=c.make(arm,seed);evalarm='delta64'
 elif folder=='d_runs':m,base=c.make('delta',seed);evalarm='delta64'
 else:m,base=b.make(arm,seed);evalarm=arm
 assert base==r['parent_sha'];m.load_state_dict(load_file(str(d/'weights.safetensors')),strict=True);m.eval();return m,r,evalarm

def task(job):
 folder,arm,seed=job;torch.set_num_threads(1);m,r,evalarm=load_endpoint(folder,arm,seed);o=P/'confirm_runs'/f'{folder}-{arm}-{seed}';o.mkdir(parents=True,exist_ok=False);metrics={};pred={}
 for f in sorted((P/'confirm_tapes').glob('*.npz')):
  metrics[f.stem],pred[f.stem]=a.evalset(m,a.load(f),evalarm)
 np.savez_compressed(o/'predictions.npz',**pred);n=au.check_preds(o/'predictions.npz',metrics,'confirm_tapes');(o/'result.json').write_text(json.dumps({'folder':folder,'arm':arm,'seed':seed,'checkpoint_sha':r['sha'],'metrics':metrics,'prediction_values_recounted':n},indent=2));print('confirm',folder,arm,seed,n,flush=True)
if __name__=='__main__':
 torch.set_num_threads(1)
 if sys.argv[1]=='prepare':prepare()
 else:
  from concurrent.futures import ProcessPoolExecutor
  assert all(SHA(P/k)==v for k,v in json.loads((P/'CONFIRM_PREFIT.json').read_text()).items())
  jobs=[(folder,r['arm'],r['seed']) for folder in ('ext_runs','c_runs','d_runs','d_control_runs') for f in sorted((P/folder).glob('*/result.json')) for r in [json.loads(f.read_text())]];assert len(jobs)==42,len(jobs)
  with ProcessPoolExecutor(4) as ex:list(ex.map(task,jobs))
  print('ALL',len(jobs),flush=True)
