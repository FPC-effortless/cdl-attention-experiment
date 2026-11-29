"""Confirm on revision worlds excluded from every current-round training stream."""
from qualify22 import *
def key(w):return (*map(int,w[0]),*map(int,w[1]),int(w[2]),int(w[3]))
def panel():
    seen=set();used_names=set(BLOCK)
    for seed in SEEDS:
        rng=np.random.default_rng(22101+seed)
        for _ in range(256):
            w,u=worlds(2,rng);seen.update((key(w),key(u)));used_names.update(names(rng))
            rng.integers(2,size=2);rng.random();rng.random()
        rng=np.random.default_rng(22401+seed)
        for _ in range(256):
            seen.add(key(worlds(1,rng)[0]))
            if rng.random()<.6:used_names.update(names(rng))
            rng.random()
    rng=np.random.default_rng(22389);ws=[];rosters=[]
    while len(ws)<128:
        w=worlds(1,rng)[0]
        if key(w) in seen:continue
        seen.add(key(w));ns=names(rng)
        while set(ns)&used_names:ns=names(rng)
        ws.append(w);rosters.append(ns)
    return ws,rosters
@torch.inference_mode()
def measure(job):
    seed,start,tag=job;m=restore(seed,start,tag);ws,rosters=panel();out={}
    for c in ('familiar','unseen','unseen_words','both'):
        groups=[]
        for w,ns in zip(ws,rosters):
            ns=ns if c in ('unseen','both') else s.NAMES
            rows=sum([render(w,ns,'facts',r) for r in ('File','Tale')],[])
            if c in ('unseen_words','both'):rows=[(t.replace('File:','Proof:').replace('Tale:','Fable:'),y) for t,y in rows]
            groups.append(rows)
        flags=[]
        for j in range(0,len(groups),16):
            z,y=s.old.forward(m,sum(groups[j:j+16],[]));flags+=(z.argmax(1)==y).reshape(-1,8).int().tolist()
        out[c]=flags
    (ROOT/f'disjoint-{start}-{tag.format(seed)}-{seed}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    while not (ROOT/'confirm-selection.json').exists():time.sleep(2)
    win=json.loads((ROOT/'confirm-selection.json').read_text())['winners']
    jobs=[]
    for start,best in win.items():
        tags={'parent',best,'ctx-{}-'+start+'-0','ctx-{}-'+start+'-0.5','ctx-{}-'+start+'-2','{}-'+start+'-independent-256'}
        jobs += [(seed,start,t) for seed in SEEDS for t in sorted(tags)]
    with ProcessPoolExecutor(4) as ex:list(ex.map(measure,jobs))
