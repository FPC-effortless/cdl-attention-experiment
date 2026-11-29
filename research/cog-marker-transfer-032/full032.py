"""Independent 48-world confirmation, excluding all enumerated fine-tuning examples."""
import confirm032 as c
from confirm032 import *
from study031 import names
@lru_cache(None)
def fresh():
    base=second()+third()+panel()
    from study031 import panels,sealed,cases
    for r in panels():base+=r
    old={key(w) for w,n,p in base};ban={x for w,n,p in base for x in n}
    for w,n in sealed()[0]+cases()[0]:old.add(key(w));ban.update(n)
    for seed in SEEDS:
        for shift,lim in ((0,736),(901,160),(2600,128),(2700,320),(2800,448),(2900,256),(3100,736),(3200,736)):
            for w,n,*_ in training(seed+shift)[:lim]:old.add(key(w));ban.update(n)
    rng=np.random.default_rng(32619);out=[]
    while len(out)<48:
        ids=rng.permutation(4);v=rng.integers(4,size=4)
        if v[0]==v[1] or len(set(v))==4:continue
        w=ids,v,int(rng.integers(2)),int(rng.choice([i for i in range(4) if i not in v[:2]]));ns=names(rng)
        if key(w) in old or ban.intersection(ns):continue
        old.add(key(w));ban.update(ns);out.append((w,ns,words(rng,7,'first')))
    return out
def main(job):
    c.unseen=fresh;c.dump=lambda name,obj:dump(name.replace('confirmation','full'),obj)
    return c.run(job)
if __name__=='__main__':
    while not ((ROOT/'choice.json').exists() and (ROOT/'occ-choice.json').exists()):time.sleep(1)
    occ=json.loads((ROOT/'occ-choice.json').read_text())['best'];tag=json.loads((ROOT/'choice.json').read_text())['best']
    with ProcessPoolExecutor(3) as ex:list(ex.map(main,[(s,tag,occ) for s in SEEDS]))
