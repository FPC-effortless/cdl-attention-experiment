import json,math,random,statistics
from pathlib import Path
root=Path(__file__).resolve().parent
x=json.loads((root/'RESULTS.json').read_text())
g=json.loads((root/'GPU_LATENCY.json').read_text())
assert x['weights']==g['sha256'] and list(x['runs'])==['native','local','history']
n=x['panel']['n']
assert n==38
ids=[r['id'] for r in x['runs']['native']['rows']]
assert len(ids)==len(set(ids))==n
rng=random.Random(1729)
def ci(d, statistic=statistics.mean):
 s=sorted(statistic(rng.choices(d,k=len(d))) for _ in range(10000))
 return [statistic(d),s[249],s[9749]]
def scores(r,mode):
 a,b=r[mode]['scores']
 return a[0]-a[1],b[0]-b[1]
def flip(r,mode):
 a,b=scores(r,mode)
 return int(a>0 and b<0)
def shift(r,mode):
 a,b=scores(r,mode)
 return a-b
d={}
for k,v in x['runs'].items():
 assert [r['id'] for r in v['rows']]==ids
 for mode in ('near','far','reset'):
  s=v['summary'][mode]
  assert s['paired']==sum(flip(r,mode) for r in v['rows'])
  assert math.isclose(s['mean_preference_shift'],statistics.mean(shift(r,mode) for r in v['rows']),abs_tol=1e-12)
  assert s['free_paired']==sum(all(r[mode]['greedy_correct']) for r in v['rows'])
 assert v['summary']['reset']['paired']==0
 assert v['summary']['reset']['direction']==0
 assert max(v['summary'][mode]['max_parity'] for mode in ('near','far'))<0.0002
for k in ('native','local'):
 old=x['runs'][k]['rows']; new=x['runs']['history']['rows']
 d[k]={m:dict(flip=ci([flip(b,m)-flip(a,m) for a,b in zip(old,new)]),shift=ci([shift(b,m)-shift(a,m) for a,b in zip(old,new)])) for m in ('near','far')}
 d[k]['gpu_paired_median_ms']=ci([b-a for a,b in zip(g['ms_per_byte'][k],g['ms_per_byte']['history'])],statistics.median)
print(json.dumps(d,indent=2))
