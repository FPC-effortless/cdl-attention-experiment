"""Audit exact title and 13-word overlap against the actual historical pretraining draws."""
import hashlib,json,re,sys
from pathlib import Path
import numpy as np
import grounded_train as g
def run(p,d):
 rows=sorted(g.panel(d),key=lambda r:g.digest(r['id'].encode()))
 titles={hashlib.sha256(' '.join(r['article'].replace('_',' ').casefold().split()).encode()).hexdigest():r['article'] for r in rows}
 term=re.compile(r'[a-z0-9]+')
 starts={}
 for r in rows:
    w=term.findall(r['doc'].decode().lower())
    for i in range(len(w)-12):starts.setdefault(w[i],{}).setdefault(tuple(w[i:i+13]),set()).add(r['id'])
 pool=[]
 assert g.sha(p)=='3347bf23ce03e788044f237434fc41af369734532c64a8cc9186a2d62681c273'
 with p.open() as f:
    for l in f:
        obj=json.loads(l);b=obj['text'].encode()
        if len(b)>512:pool.append((obj['id'].removeprefix('wiki:'),b))
 rand=np.random.default_rng(9301)
 weights=np.array([len(b)-512 for _,b in pool],dtype=np.float64);weights/=weights.sum()
 ix=rand.choice(len(pool),size=(1200,8),p=weights)
 pos=np.asarray([[rand.integers(len(pool[j][1])-512) for j in rr] for rr in ix])
 assert hashlib.sha256(np.stack([ix,pos]).astype('<i8').tobytes()).hexdigest()=='856f1268b130550e3e5fb11b3504ebb346235553bc9ed0ed658f1b569b981dca'
 grams=set(); same=set()
 for j,o in zip(ix.ravel(),pos.ravel(),strict=True):
    h,b=pool[j]
    if h in titles:same.add(titles[h])
    w=term.findall(b[o:o+513].decode(errors='ignore').lower())
    for i in range(1,len(w)-13):
        bucket=starts.get(w[i])
        if bucket:grams.update(bucket.get(tuple(w[i:i+13]),()))
 out={r['id']:{'sampled_title':r['article'] in same,'sampled_13gram':r['id'] in grams} for r in rows}
 for label,s in [('curve_dev',rows[:192]),('remaining_dev',rows[192:])]:
    print(label,len(s),sum(out[r['id']]['sampled_title'] for r in s),sum(out[r['id']]['sampled_13gram'] for r in s),flush=True)
 g.put(d.parent/'OVERLAP.json',out)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
