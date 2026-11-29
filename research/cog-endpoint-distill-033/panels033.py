from fit033 import *
from study031 import key,cases,sealed,panels
from marker032 import panel
from replicate import second
from search22 import BLOCK
def write(dest='worlds.json',seed_value=33981,exclude=(),size=96):
    rows=panel()+fresh()+independent()+second()+third()+list(exclude)
    for v in panels():rows+=v
    ban={n for w,ns,p in rows for n in ns}|set(BLOCK);old={key(w) for w,n,p in rows}
    for w,ns in sealed()[0]+cases()[0]:old.add(key(w));ban.update(ns)
    for seed in SEEDS:
        for shift,n in ((0,736),(901,160),(2600,128),(2700,320),(2800,448),(2900,256),(3100,736),(3200,736),(3300,736)):
            for w,ns,*_ in training(seed+shift)[:n]:old.add(key(w));ban.update(ns)
    pool=[''.join((a,b,c)) for a,b,c in itertools.product('ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz','abcdefghijklmnopqrstuvwxyz') if ''.join((a,b,c)) not in ban]
    rng=np.random.default_rng(seed_value);rng.shuffle(pool)
    rows=[]
    while len(rows)<size:
        ids=rng.permutation(4);v=rng.integers(4,size=4)
        if v[0]==v[1] or len(set(v))==4:continue
        w=ids.tolist(),v.tolist(),int(rng.integers(2)),int(rng.choice([i for i in range(4) if i not in v[:2]]))
        if key(w) in old:continue
        old.add(key(w));rows.append((w,[pool.pop() for _ in range(4)],words(rng,7,'first')))
    dump(dest,rows)
if __name__=='__main__':write()
