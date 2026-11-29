import json,collections,sys,time,glob
from pathlib import Path
import numpy as np, torch
from safetensors.torch import load_file
import run as a, audit005 as au, confirm005 as co
P=a.P;SHA=a.SHA

def audit_data():
 prev=set();train=set();ordered=set();test=set();rows=0;labels=0;previous_overlap=0;own_overlap=0;dupes=0;order_overlap=0
 for fld in ('tapes','extend_tapes','refine_tapes'):
  for f in (P/fld).glob('*.npz'):
   with np.load(f) as z:
    for k in ('x','cx'):
     if k in z:prev.update(co.canonical(x) for x in z[k])
 for f in (P/'invariance_tapes').glob('train*.npz'):
  with np.load(f) as z:
   for x,ax,q,y,ay,rev in zip(z['x'],z['ax'],z['q'],z['y'],z['ay'],z['rev']):
    a0=au.parse(x);a1=au.parse(ax);assert [k for k,v in a0]==[k for k,v in a1];p={};inv={}
    for (_,v),(_,v1) in zip(a0,a1):
     if v in p:assert p[v]==v1
     if v1 in inv:assert inv[v1]==v
     p[v]=v1;inv[v1]=v
    for xx,yy,rec in ((x,y,a0),(ax,ay,a1)):
     assert np.array_equal(au.labels(rec,q)[0],yy);assert bool(len(rec)>len(dict(rec)))==bool(rev);assert all((ord(k[0])-97+ord(k[1])-97)%4!=0 for k in dict(rec));train.add(co.canonical(xx));ordered.add(rec);labels+=2;rows+=1
 for f in (P/'invariance_tapes').glob('*.npz'):
  if f.name.startswith('train'):continue
  with np.load(f) as z:
   for x,cx,q,y,cy in zip(z['x'],z['cx'],z['q'],z['y'],z['cy']):
    for xx,yy in ((x,y),(cx,cy)):
     rec=au.parse(xx);assert np.array_equal(au.labels(rec,q)[0],yy);w=co.canonical(xx);previous_overlap+=int(w in prev);own_overlap+=int(w in train);dupes+=int(w in test);order_overlap+=int(rec in ordered);test.add(w);labels+=2
    assert cy[0]!=y[0] and cy[1]==y[1]
 assert own_overlap==0 and dupes==0 and order_overlap==0
 return {'actual_training_inputs':rows,'unique_training_final_tables':len(train),'own_overlap':own_overlap,'previous_phase_overlap':previous_overlap,'within_eval_duplicates':dupes,'reconstructed_labels':labels}

def replay(job):
 folder,arm,seed=job;torch.set_num_threads(1);m,r,evalarm=co.load_endpoint(folder,arm,seed);rd=P/folder/f'{arm}-{seed}';n=au.check_preds(rd/'predictions.npz',r['metrics'],'invariance_tapes');replayed=0
 with np.load(rd/'predictions.npz') as z:
  for k in z.files:
   _,p=a.evalset(m,a.load(P/'invariance_tapes'/f'{k}.npz'),evalarm);assert np.array_equal(p,z[k]);replayed+=p.size
 print('replayed',folder,arm,seed,n,flush=True);return {'folder':folder,'arm':arm,'seed':seed,'recounted':n,'replayed':replayed}
if __name__=='__main__':
 torch.set_num_threads(1)
 from concurrent.futures import ProcessPoolExecutor
 da=audit_data();print('D DATA',da,flush=True)
 for f in ('D_PREFIT.json','D_CONTROL_PREFIT.json','CONFIRM_PREFIT.json'):
  lock=json.loads((P/f).read_text());assert all(SHA(P/k)==v for k,v in lock.items());print('PINS',f,len(lock),flush=True)
 jobs=[(folder,r['arm'],r['seed']) for folder in ('d_runs','d_control_runs') for p in sorted((P/folder).glob('*/result.json')) for r in [json.loads(p.read_text())]];assert len(jobs)==18
 with ProcessPoolExecutor(3) as e:res=list(e.map(replay,jobs))
 out={'data':da,'rows':res,'fits':len(res),'replayed':sum(x['replayed'] for x in res),'recounted':sum(x['recounted'] for x in res)};(P/'AUDIT_D.json').write_text(json.dumps(out,indent=2));print('COMPLETE',out['replayed'],flush=True)
