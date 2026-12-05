from collections import defaultdict
from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq
p=Path(__file__).parent
r=json.loads((p/'RESULTS.json').read_text())
assert len(r['rows'])==6
raw=pq.read_table(p/'data/test.parquet').to_pylist()
y=np.asarray([x['label'] for x in raw])
ids=[x['sentence_id'] for x in raw]
assert r['test_predicate_ids']==[[x['sentence_id'],x['pred_token']] for x in raw]
sets=defaultdict(list)
for i,k in enumerate(ids):sets[k].append(i)
groups=list(sets.values()); mixed=np.asarray([set(y[g])=={0,1} for g in groups])
models={k:sorted([x for x in r['rows'] if x['arm']==k],key=lambda x:x['seed']) for k in ('local','attention')}
assert all(len(x)==3 for x in models.values())
scores={k:np.array([x['predictions'] for x in v])==y for k,v in models.items()}
diff=scores['local'].mean(0)-scores['attention'].mean(0)
mixed_diff=[scores['local'][:,g].all(1).mean()-scores['attention'][:,g].all(1).mean() for g in groups]
stats=np.array([[int((y[g]==0).sum()),int((y[g]==1).sum()),diff[np.array(g)[y[g]==0]].sum(),diff[np.array(g)[y[g]==1]].sum(),m,mv] for g,m,mv in zip(groups,mixed,mixed_diff)])
rng=np.random.default_rng(41023); vals=[]
for _ in range(4000):
    s=stats[rng.integers(len(groups),size=len(groups))].sum(axis=0)
    vals.append(((s[2]/s[0]+s[3]/s[1])/2,s[5]/s[4]))
ci=np.quantile(vals,[.025,.975],axis=0).T.tolist()
out=dict(rows={},paired_bootstrap_local_minus_attention={'by_sentence_with_seeds_averaged':True,'resamples':4000,'balanced_accuracy_95_interval':ci[0],'mixed_exact_rate_95_interval':ci[1]})
for arm,rr in models.items():
    out['rows'][arm]={k:float(np.mean([x['test'][k] for x in rr])) for k in ('accuracy','balanced_accuracy','macro_f1','mixed_exact','false_confirmed')}
    out['rows'][arm]['per_seed_mixed']=[x['test']['mixed_exact'] for x in rr]
    out['rows'][arm]['per_seed_false_confirmed']=[x['test']['false_confirmed'] for x in rr]
    out['rows'][arm]['parameters']=rr[0]['params']
out['results_count']=len(r['rows'])
(p/'SUMMARY.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
