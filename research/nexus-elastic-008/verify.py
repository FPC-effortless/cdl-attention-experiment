import collections,hashlib,math,json
from pathlib import Path
r=json.load(open('RESULTS.json'));f=json.load(open('FITS.json'))
assert len(f)==9; combos=set(); seeds=collections.defaultdict(list)
for x in f:
 k=(x['seed'],x['mode']);assert k not in combos;combos.add(k)
 seeds[x['seed']].append(x)
 p=Path('checkpoints')/f"{x['seed']}-{x['mode']}.pt"
 assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==x['deploy_hash']
 assert x['chunk_error']<1e-4
for s,fs in seeds.items():
 assert len({x['init'] for x in fs})==len({x['batches_sha256'] for x in fs})==1
 assert len({x['mask_sha256'] for x in fs})==1
rows=[json.loads(l) for l in open('per-document.jsonl')]
docs={k:{x['id']:x['bytes'] for x in v} for k,v in r['data_manifest'].items()}
seen=set()
for x in rows:
 k=(x['seed'],x['mode'],x['group'],x['id'])
 assert k not in seen
 seen.add(k)
 assert docs[x['group']][x['id']]==x['n']+1
for g,a in r['aggregate'].items():
 for mode,v in a['mean_bpb'].items():
  sample=[x for x in rows if x['group']==g and x['mode']==mode]
  assert len(sample)==3*len(docs[g])
  assert math.isclose(sum(x['bits'] for x in sample)/sum(x['n'] for x in sample),v,rel_tol=1e-12)
print(f'Verified 9 deployment checkpoints, matched initialization and exposure, and {len(rows)} scored document rows.')
