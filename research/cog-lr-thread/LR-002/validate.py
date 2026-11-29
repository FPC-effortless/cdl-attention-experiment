from experiment import *
from collections import Counter
import platform
# Check serialized episode leakage and separately count graph topology overlap.
train_rng=np.random.default_rng(4821);train_x=set();train_mp=set()
for _ in range(320):
    x,mp,y,q=episodes(train_rng,32)
    train_x.update(map(tuple,x.tolist()));train_mp.update(map(tuple,mp.tolist()))
leakage=[]
for hop in range(1,8):
    x,mp,y,q=episodes(np.random.default_rng(2026112900+hop),512,hop)
    leakage.append(dict(hop=hop,test_episodes=512,exact_serialized_input_overlap=sum(tuple(a) in train_x for a in x.tolist()),graph_identity_overlap=sum(tuple(a) in train_mp for a in mp.tolist()),unique_serialized_inputs=len(set(map(tuple,x.tolist())))))
print('leakage',leakage)
# Verify result counts from independent per-episode records and cross-check paired IDs.
results={}; reference=None
for f in sorted(ROOT.glob('*_eval.json')):
    report=json.loads(f.read_text());rows=json.loads((ROOT/f.name.replace('_eval.json','_predictions.json')).read_text());assert len(rows)==3584
    ids=[(a['hop'],a['episode'],a['target'],a['cf_target'],a['query']) for a in rows];assert len(set((a[0],a[1]) for a in ids))==3584
    if reference is None:reference=ids
    else:assert ids==reference
    for summary in report['summary']:
        r=[a for a in rows if a['hop']==summary['hop']];assert len(r)==512
        for key in ('direct','direct8','direct_query','typed','typed1','typed0','typed_wrong','typed_zero','typed_query','typed_shuffle'):
            if key in summary:assert sum(a[key]==a['target'] for a in r)==summary[key]
        for key in ('role_exact','key_exact','value_exact','bank0_cells','bank1_cells','bank0_exact','bank1_exact'):
            if key in summary:assert sum(a[key] for a in r)==summary[key]
        cf=[a for a in r if a['target']!=a['cf_target']];assert len(cf)==summary['cf_changed_n']
        for key in ('direct','typed'):
            if key+'_cf_pair_correct' in summary:assert sum(a[key]==a['target'] and a[key+'_cf']==a['cf_target'] for a in cf)==summary[key+'_cf_pair_correct']
    results[f.stem]={k:sum(s.get(k,0) for s in report['summary']) for k in ('n','direct','typed','typed1','typed0','typed_wrong','typed_zero','typed_query','typed_shuffle','bank0_exact','bank1_exact','cf_changed_n','typed_cf_pair_correct')};results[f.stem]['one_hop_direct']=report['summary'][0]['direct'];results[f.stem]['one_hop_typed']=report['summary'][0].get('typed');results[f.stem]['params']=json.loads((ROOT/f.name.replace('_eval.json','_train.json')).read_text())['params']
ext={}
for f in sorted(ROOT.glob('*_extension.json')):
    s=json.loads(f.read_text());r=json.loads((ROOT/f.name.replace('_extension.json','_extension_predictions.json')).read_text());assert len(r)==3584
    for h in s:
        a=[z for z in r if z['hop']==h['hop']];assert len(a)==512
        for k,v in h.items():
            if k not in ('hop','n','bank_exact'):assert sum(z[k]==z['target'] for z in a)==v
        assert sum(z['bank_exact'] for z in a)==h['bank_exact']
    ext[f.stem]={k:sum(z[k] for z in s) for k in s[0] if k!='hop'}
result=dict(validated=True,training_unique_inputs=len(train_x),training_unique_graphs=len(train_mp),episode_overlap=leakage,primary=results,extensions=ext,environment={'torch':torch.__version__,'numpy':np.__version__,'python':platform.python_version(),'cpu':platform.machine(),'cuda_available':torch.cuda.is_available()})
(ROOT/'validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
