import numpy as np,json
from pathlib import Path
P=Path(__file__).parent; R=P.parent/'cog_lr_006'
a=np.load(R/'episodes.npz'); c=np.load(R/'candidate_sets.npz'); r=np.load(R/'ranking_evaluation.npz'); truth=a['truth']; n=len(truth); out=[]
for seed in [5101,5102,5103]:
 tag=f'frozen_aux_{seed}'; p=r[tag]; keep=(p!=3).all(-1); hret=[]; full=[]; t4=[]
 ranks=r['ranks'][list(r['names']).index(tag)]
 for i in range(n):
  h=c['h'][c['offset'][i]:c['offset'][i+1]]; hret.append(bool(keep[i,truth[i,0]])); full.append(bool(keep[i,h[:,0]].all())); t4.append(bool(truth[i,0] in ranks[i,:4]))
 rec={'seed':seed,'n':n,'geometry_recall':sum(hret),'hypothesis_retention':sum(hret),'complete_set_preserved':sum(full),'mean_geometries_retained':float(keep.sum(1).mean()),'max_geometries':int(keep.sum(1).max()),'table_exact':int((p==a['table']).all(-1).sum()),'top4_recall':sum(t4)};out.append(rec);print(rec)
(P/'screen_summary.json').write_text(json.dumps(out,indent=2))
