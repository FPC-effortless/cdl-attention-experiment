"""Aggregate only audited results. No reruns, no filtering by outcome."""
from pathlib import Path
import json,numpy as np
rows=[]
for p in sorted(Path('runs').glob('*/metrics.json')):
 r=json.loads(p.read_text());a=json.loads((p.parent/'caption_audit.json').read_text());r['audit']=a;rows.append(r)
assert len(rows)==10 and all(r['audit']['same_order_and_panel_as_002'] for r in rows)
groups={}
for arm,var in sorted({(r['config']['arm'],r['config']['variant']) for r in rows}):
 q=[r for r in rows if r['config']['arm']==arm and r['config']['variant']==var];assert {r['config']['seed'] for r in q}=={1001,1002};v={}
 for sp in ('1','2'):
  v[sp]={k:float(np.mean([r[sp][k] for r in q])) for k in ('teacher_forced_bpp','foreground_bpp','foreground_tf_acc')};v[sp]['sample_mean']={k:float(np.mean([r[sp]['sample'][k] for r in q])) for k in q[0][sp]['sample']};v[sp]['greedy_mean']={k:float(np.mean([r[sp]['greedy'][k] for r in q])) for k in q[0][sp]['greedy']};v[sp]['caption_audit_mean']={k:float(np.mean([r['audit']['splits'][sp][k] for r in q])) for k in q[0]['audit']['splits'][sp]}
 groups[f'{arm}/{var}']=v
summary={'status':'completed procedural development diagnostic, no promotion','runs':len(rows),'parameter_range':[min(r['config']['params'] for r in rows),max(r['config']['params'] for r in rows)],'exposure':sum(r['target_exposure'] for r in rows),'checkpoint_audits':len(rows),'verified_generation_metric_records':len(rows)*4,'samples':sum(r[k]['sample']['n'] for r in rows for k in ('1','2')),'greedy_images':sum(r[k]['greedy']['n'] for r in rows for k in ('1','2')),'sample_exact_images':sum(r[k]['sample']['exact_images'] for r in rows for k in ('1','2')),'greedy_nonempty_images':sum(r[k]['greedy']['nonempty'] for r in rows for k in ('1','2')),'caption_counterfactual_delta_range_bpp':[min(r['audit']['splits'][k]['wrong_hue_delta_bpp'] for r in rows for k in ('1','2')),max(r['audit']['splits'][k]['wrong_hue_delta_bpp'] for r in rows for k in ('1','2'))],'by_arm':groups}
Path('summary.json').write_text(json.dumps(summary,indent=2)+'\n')
