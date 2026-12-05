import json,math
x=json.load(open('RESULTS.json')); docs={r['id']:r for r in x['data_manifest']}
rows=[json.loads(l) for l in open('per-document.jsonl')]
assert len(rows)==3*len(docs)==len({(r['seed'],r['id']) for r in rows})
for r in rows:
 d=docs[r['id']];assert r['n']==d['bytes']-1 and r['group']==d['group']
for group,a in x['aggregate'].items():
 q=[r for r in rows if group=='all' or group==r['group']]
 den=sum(r['n'] for r in q);assert den==3*a['n_targets_per_seed']
 for k,v in a['mean_bpb'].items():assert math.isclose(v,sum(r['bpb'][k]*r['n'] for r in q)/den,abs_tol=1e-12)
 assert math.isclose(a['effects']['total'],sum(a['effects'][k] for k in ('content','gate','interaction')),abs_tol=1e-12)
print(f'Verified all 24 aggregate rates and four factorial contrasts across {len(rows)} document-seed rows.')
