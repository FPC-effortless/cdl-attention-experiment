"""Check compositional transfer with independent, repeated-digit worlds and new source pairs per world."""
from check025 import *
@lru_cache(None)
def alternate_panel():
    rng=np.random.default_rng(25592)
    trained_names={n for seed in SEEDS for _,ns,*_ in training(seed) for n in ns}
    trained_words={v for seed in SEEDS for row in training(seed) for v in row[2]}
    structures=set();cases=[];pairs=[]
    while len(cases)<96:
        ids=rng.permutation(4);v=rng.integers(4,size=4)
        if v[0]==v[1] or len(set(v))==4:continue
        target=int(rng.integers(2));new=int(rng.choice([n for n in range(4) if n not in v[:2]]))
        w=(ids,v,target,new)
        if key(w) in structures:continue
        structures.add(key(w));ns=names(rng)
        while trained_names.intersection(ns):ns=names(rng)
        def word():return ''.join(rng.choice(list(a)) for a in ('BCDFGHJKLMNPRSTVWZ','aeiou','bcdfghjklmnprstvwz','aeiou'))
        a,b=word(),word()
        while a in trained_words or b in trained_words or a==b:a,b=word(),word()
        trained_words.update((a,b));cases.append((w,ns));pairs.append((a,b))
    return cases,pairs

def run(job):
    seed,arm,mode,toggle=job
    actual=(arm[0],arm[1],int(not arm[2])) if toggle else arm
    m=build(seed,actual[2])
    if mode!='parent':m.load_state_dict(torch.load(ROOT/f'long-{seed}-{name(arm)}-{mode}-640.pt',weights_only=True))
    d,p=alternate_panel()
    outputs={pos:evaluate(m,'match',pos,d,p,True) for pos in ('near','far')}
    (ROOT/f'robust-{seed}-{name(arm)}-{mode}-{toggle}.json').write_text(json.dumps(outputs,separators=(',',':')))

if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(run,[(s,(0,0,0),'parent',0) for s in SEEDS]))
        while not (ROOT/'final-selection.json').exists():time.sleep(2)
        best=final_choice()
        jobs={(s,arm,m,0) for s in SEEDS for arm in (best[0],(0,0,0)) for m in ('fresh','replay')}
        if best[0][2]:jobs.update((s,*best,1) for s in SEEDS)
        list(pool.map(run,sorted(jobs)))
