"""Recompute generated-image metrics from stored arrays and aggregate all 12 runs."""
import json,math,hashlib
from pathlib import Path
import numpy as np
from controls import metrics
paths=sorted(Path('runs').glob('*/metrics.json'));assert len(paths)==12
r=[json.loads(f.read_text()) for f in paths];a=np.load('procedural.npz')['attrs'];p=np.load('procedural.npz')['pixels'];checked=0
for f,x in zip(paths,r):
 for k in ('1','2'):
  z=np.load(f.parent/f'{k}_generation.npz');ids=z['ids'];assert ids.tolist()==x['config']['panels'][k][:12] and np.array_equal(z['target'],p[ids]);
  for mode in ('sample','greedy'):
   q=metrics(z[mode],z['target'],a[ids]);assert all(abs(q[t]-x[k][mode][t])<1e-6 for t in q),(f,k,mode,q,x[k][mode]);checked+=1
summary={'runs':len(r),'parameter_range':[min(x['config']['params'] for x in r),max(x['config']['params'] for x in r)],'exposure':sum(x['target_exposure'] for x in r),'raw_generation_metric_records_verified':checked,'checkpoint_audits':len(list(Path('runs').glob('*/caption_audit.json'))),'sample_images':sum(x[k]['sample']['n'] for x in r for k in ('1','2')),'greedy_images':sum(x[k]['greedy']['n'] for x in r for k in ('1','2')),'sample_exact_images':sum(x[k]['sample']['exact_images'] for x in r for k in ('1','2')),'greedy_nonempty_images':sum(x[k]['greedy']['nonempty'] for x in r for k in ('1','2')),'by_arm':{}}
for arm in ('HH','U','HHconv','UAconv','A0','GRU'):
 q=[x for x in r if x['config']['arm']==arm];assert {x['config']['seed'] for x in q}=={1001,1002};res={'params':q[0]['config']['params'],'train_seconds_mean_concurrent':float(np.mean([x['train_seconds'] for x in q]))}
 for k in ('1','2'):
  res[k]={t:float(np.mean([x[k][t] for x in q])) for t in ('teacher_forced_bpp','foreground_bpp','foreground_tf_acc')};res[k]['sample_mean']={t:float(np.mean([x[k]['sample'][t] for x in q])) for t in q[0][k]['sample']};res[k]['greedy_mean']={t:float(np.mean([x[k]['greedy'][t] for x in q])) for t in q[0][k]['greedy']}
 summary['by_arm'][arm]=res
h=[]
for f in Path('runs').glob('*/caption_audit.json'):
 for v in json.loads(f.read_text())['splits'].values():h.append(v['wrong_hue']['fg_bpp']-v['correct']['fg_bpp'])
summary['max_absolute_wrong_hue_foreground_bpp_delta']=max(map(abs,h));summary['status']='early-learning procedural diagnostic only; no art-quality or architecture promotion';Path('summary.json').write_text(json.dumps(summary,indent=2));print('Verified generation records',checked,'reloaded checkpoints',summary['checkpoint_audits'])
