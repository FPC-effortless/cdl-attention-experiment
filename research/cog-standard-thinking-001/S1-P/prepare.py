import hashlib,json,random,zipfile,io,itertools
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
sha=lambda x:hashlib.sha256(x).hexdigest()
Z=Path('/mnt/data/alg001-corpus.zip')
assert Z.exists()
with zipfile.ZipFile(Z) as z:
    m=json.loads(z.read('manifest.json')); assert sha(z.read('manifest.json'))=='2955e5b6e772cf4539615b0585c1b522f7cf168c3c8e47c95b29dc97dda40c35'
    # Verify streaming without storing private original dataset or entire file in memory.
    for n,h in m['files'].items():
        H=hashlib.sha256()
        with z.open(n) as f:
            for block in iter(lambda:f.read(4<<20),b''):H.update(block)
        assert H.hexdigest()==h,n
    # Extract exact data to scratch only; never publish text on public GitHub.
    tmp=P/'corpus';tmp.mkdir(exist_ok=True)
    for f in ['train.bin','dev.bin','train_starts.npy','dev_starts.npy','train_offsets.npy','dev_offsets.npy']:
        z.extract(f,tmp)
    (P/'corpus_manifest.json').write_bytes(z.read('manifest.json'))
    print('Corpus file hashes 8/8',flush=True)
# Independent train and development draws use pre-existing train/development splits.
# All language dev documents are historically exposed; only regression, not new confirmation.
rng=np.random.default_rng(202611290211)
lang={}
for split,n in [('train',1024),('dev',256)]:
    f=np.memmap(tmp/f'{split}.bin',mode='r',dtype=np.uint8); starts=np.load(tmp/f'{split}_starts.npy');offsets=np.load(tmp/f'{split}_offsets.npy')
    # Each starts entry was originally a valid 769-byte contiguous window.
    s=rng.choice(starts,size=n,replace=False); arr=np.stack([f[int(a):int(a)+65] for a in s]);assert arr.shape==(n,65)
    # independently check every sampled window lies in one document (offsets include endpoint or start positions)
    assert all(np.searchsorted(offsets,a,side='right')==np.searchsorted(offsets,a+64,side='right') for a in s)
    lang[split]=arr;lang[split+'_starts']=s
np.savez(P/'language_tape.npz',**lang)
# Random identities from same alphabet; train and evaluation names disjoint.
r=random.Random(202611290212);names=[''.join(c) for c in itertools.product('ABCDEFGHIJKLMNOPQRSTUVWXYZ',repeat=2)];r.shuffle(names)
sets={'train':names[:480],'dev':names[480:578],'shift':names[578:]};used=set()
def make(n,group,delay=0,alt=False):
    rows=[]
    while len(rows)<n:
        a,b,c=r.sample(sets[group],3);v,w,u,t=r.sample('12345678',4);order=r.randrange(2);sig=(a,b,c,v,w,u,t,order)
        if sig in used:continue
        used.add(sig);s=':' if alt else '=';sep='|' if alt else ';';pairs=[a+s+v,b+s+w];pairs=pairs[::(-1 if order else 1)];base=sep.join(pairs)+sep;filler=('~'*delay)
        pre=base+c+s+t+sep+filler;post=base+a+s+u+sep+filler
        p=[pre+'?'+a+s,pre+'?'+b+s,post+'?'+a+s,post+'?'+b+s]
        rows.append({'prompts':p,'targets':[ord(x) for x in [v,w,u,w]],'owners':[a,b,c],'values':[v,w,u,t],'order':order})
    return rows
panels={'train':make(1024,'train'),'dev':make(256,'dev'),'long':make(128,'shift',64),'syntax':make(128,'shift',0,True)}
(P/'facts.json').write_text(json.dumps(panels,separators=(',',':'))+'\n');(P/'identity_splits.json').write_text(json.dumps(sets,sort_keys=True)+'\n')
print('panels', {k:len(v) for k,v in panels.items()},'language', {k:v.shape for k,v in lang.items()})
