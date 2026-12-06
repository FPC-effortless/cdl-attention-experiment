"""Real held-out article completions and deterministic long-passage training draws."""
import hashlib,json,re
from pathlib import Path
import numpy as np

L,B,SEED=768,8,586713
PLAN=(240,720,1440)
WORD=re.compile(rb'(?<= )([A-Z][A-Za-z]{4,19})(?![A-Za-z])')
TOK=re.compile(rb'[A-Za-z]+')
HEADING=re.compile(r'^\s*=\s+([^=\n]+?)\s+=\s*$')
WIKI_VALID='204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'
WIKI_TRAIN='3347bf23ce03e788044f237434fc41af369734532c64a8cc9186a2d62681c273'
WIKI_DEV='002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca'
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def h(x):return hashlib.sha256(x).hexdigest()
def jd(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def docs(p):
    with p.open() as a:
        return [(r['id'],r['text'].encode()) for r in map(json.loads,a)]

DWIE='e9d2c7b377c1fe4e5197243a8fac6e89b81137ff28cc6efaac528f82bda3c226'
def panel(source):
    assert sha(source)==DWIE
    with source.open() as fd:
        rows=list(map(json.loads,fd))
    assert len(rows)==673 and len({r['id'] for r in rows})==673
    registered={'dwie:'+r['id']:r['text'].encode() for r in rows if r['fold']=='dev'}
    assert len(registered)==82
    ordered=sorted(registered,key=lambda k:h(('heldout-v1:'+k).encode()))
    out=[]
    for k in ordered:
        raw=registered[k]
        opted=[]
        for mt in WORD.finditer(raw):
            at=mt.start(1); target=mt[1]
            if at<=290 or (at<len(raw) and raw[at-1:at]!=b' '):continue
            start=max(0,at-577)
            loc=raw.find(b' ',start,start+22)
            if loc<0:continue
            prefix=raw[loc+1:at-1]
            if len(prefix)<260 or prefix[-96]&192==128:continue
            key=rb'(?<![A-Za-z])'+re.escape(target)+rb'(?![A-Za-z])'
            if not re.search(key,prefix[:-96],re.I) or target.lower() in prefix[-96:].lower():continue
            opted.append((h(k.encode()+at.to_bytes(8,'little')),prefix,target))
        for _,prefix,target in sorted(opted):
            n=len(prefix)-96; candidate=None
            for d in ordered[ordered.index(k)+1:]+ordered[:ordered.index(k)]:
                pp=registered[d]
                loc=pp.find(b'\n')
                if loc<0:continue
                pp=pp[loc+1:loc+1+n]
                if len(pp)!=n or target.lower() in pp.lower():continue
                try: pp.decode(); prefix.decode()
                except UnicodeDecodeError:continue
                candidate=pp;break
            if candidate is None:continue
            ps={'full':prefix.decode(),'foil':(candidate+prefix[-96:]).decode(),'local':prefix[-96:].decode()}
            assert len(ps['full'].encode())==len(ps['foil'].encode())
            out.append(dict(id=k,target=' '+target.decode(),prompts=ps));break
        if len(out)==64:break
    assert 32<=len(out)<=64,len(out)
    return out

def make_draw(pool,oldset):
    wi=np.array([i for i,(k,t) in enumerate(pool) if k.startswith('wiki:') and len(t)>L])
    di=np.array([i for i,(k,t) in enumerate(pool) if k.startswith('dwie:') and len(t)>L])
    avail=np.array([len(t)-L for _,t in pool])
    r=np.random.default_rng(SEED); used=set(oldset); bank=[]
    # At most one named recurrence per candidate article, taking real contiguous bytes unchanged.
    for i in r.permutation(wi)[:10000]:
        raw=pool[i][1]
        prev={}; options=[]
        for m in WORD.finditer(raw[:18000]):
            at=m.start(1); key=m[1].lower(); p=prev.get(key,-10**8)
            prev[key]=at
            if not 160<=at-p<=500 or at<640: continue
            start=at-640
            if start+L>=len(raw) or (int(i),start) in used:continue
            options.append(start)
        if options:bank.append((int(i),int(options[r.integers(len(options))])))
    assert len(bank)>=PLAN[-1]*2,len(bank)
    planned=[bank[i] for i in r.permutation(len(bank))[:PLAN[-1]*2]]
    reserved=set(planned);named=iter(planned)
    weights={k:w/sum(w) for k,w in ((0,avail[wi]),(1,avail[di]))}
    indices={0:wi,1:di}
    draws=[]
    for _ in range(PLAN[-1]):
        batch=[next(named),next(named)]
        assert not any(v in used for v in batch)
        used.update(batch)
        for kind,num in ((0,5),(1,1)):
            for _ in range(num):
                while True:
                    i=int(r.choice(indices[kind],p=weights[kind]))
                    j=int(r.integers(avail[i]));v=(i,j)
                    if v not in used and v not in reserved:break
                used.add(v);batch.append(v)
        draws.extend(batch)
    return draws,len(bank)
