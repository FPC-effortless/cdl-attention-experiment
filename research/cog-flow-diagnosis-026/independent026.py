"""Independent repeated-digit panel; include novel source pairs and random owner names."""
from train026 import *
from learn025 import names,evaluate,key
import time
def panel():
    rng=np.random.default_rng(26301)
    forbidden={n for seed in SEEDS for w,ns,*_ in training(seed+2600)[:128] for n in ns}
    forbidden.update(n for seed in SEEDS for w,ns,*_ in training(seed) for n in ns)
    seen=set();records=[]
    while len(records)<96:
        v=rng.integers(4,size=4);ids=rng.permutation(4)
        if v[0]==v[1] or len(set(v))==4:continue
        w=ids,v,int(rng.integers(2)),int(rng.choice([n for n in range(4) if n not in v[:2]]))
        if key(w) in seen:continue
        seen.add(key(w));ns=names(rng)
        while forbidden.intersection(ns):ns=names(rng)
        records.append((w,ns))
    return records

def check(job):
    seed,arm=job;m=build(seed,0)
    path=STAGES/f'long-{seed}-000-fresh-640.pt' if arm=='parent' else ROOT/f'{seed}-{arm}.pt'
    m.load_state_dict(torch.load(path,weights_only=True))
    out=measure(m,panel(),(('Reld','Vusp'),('Torb','Nelk'),('Lurb','Kept'),('Jist','Garn')))
    (ROOT/f'confirm-{seed}-{arm}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(check,[(s,'parent') for s in SEEDS]))
        while not (ROOT/'selection.json').exists():time.sleep(2)
        best=json.loads((ROOT/'selection.json').read_text())['best']
        list(ex.map(check,itertools.product(SEEDS,sorted(set((best,'000'))))))
