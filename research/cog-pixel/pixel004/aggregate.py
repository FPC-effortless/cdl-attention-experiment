import json,collections
from pathlib import Path
import numpy as np

def mean(rows,keys):return {k:float(np.mean([x[k] for x in rows])) for k in keys}
def agg(rows):
 return {**mean(rows,['mean_iou','hue_micro','hue_per_image','foreground_fraction','pixel_accuracy']),**{k:sum(x[k] for x in rows) for k in ['n','nonempty','exact']}}
A=[json.loads(p.read_text()) for p in sorted(Path('runs').glob('*/metrics.json'))];B=[(p,json.loads(p.read_text())) for p in sorted(Path('runs_b').glob('*/*/metrics.json'))];C=json.loads(Path('controls_b/metrics.json').read_text());D=json.loads(Path('counterfactual.json').read_text());out=dict(stage_a={},stage_b={},controls={},counterfactual={},audit=json.loads(Path('audit.log').read_text()))
for arm in sorted({r['source_run'].rsplit('-',1)[0] for r in A}):
 a=[r for r in A if r['source_run'].rsplit('-',1)[0]==arm];out['stage_a'][arm]={k:dict(diagnostic=mean([r[k]['diagnostic'] for r in a],['mean_q_on_fg','mean_q_on_bg','binary_fg_recall','joint_fg_recall','binary_accuracy']),modes={m:agg([r[k]['modes'][m] for r in a]) for m in ('joint','occupancy','hue','sample')}) for k in ('1','2')}
for arm in sorted({p.parts[1].rsplit('-',1)[0] for p,r in B}):
 out['stage_b'][arm]={};out['counterfactual'][arm]={}
 for s in (96,192):
  a=[r for p,r in B if p.parts[1].rsplit('-',1)[0]==arm and r['step']==s];out['stage_b'][arm][s]={k:dict(**mean([r[k] for r in a],['marginal_bpp','foreground_marginal_bpp']),modes={m:agg([r[k]['modes'][m] for r in a]) for m in ('joint','occupancy','hue','sample')}) for k in ('1','2')};b=[r for r in D if r['run'].rsplit('-',1)[0]==arm and r['step']==s];out['counterfactual'][arm][s]={k:mean([r[k] for r in b],list(b[0][k])) for k in ('1','2')}
for s in (96,192):
 a=[r for r in C if r['step']==s];out['controls'][s]={k:{m:agg([r['splits'][k][m] for r in a]) for m in ('joint','occupancy','hue','sample','structured')} for k in ('1','2')}
Path('summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
