from confidence028 import *
from learn025 import names,key,evaluate
from sealed027 import fresh
from functools import lru_cache
@lru_cache(None)
def cases():
    rng=np.random.default_rng(28417);words=set();records=[];pairs=[];long=[]
    banned={n for seed in SEEDS for w,ns,*_ in training(seed+2800)[:448] for n in ns}
    banned.update(n for _,ns in fresh()[0] for n in ns)
    for shift,limit in [(0,736),(901,160),(2600,128),(2700,320)]:
        for seed in SEEDS:banned.update(n for _,ns,*_ in training(seed+shift)[:limit] for n in ns)
    known={key(w) for w,_ in fresh()[0]};seen=set()
    while len(records)<48:
        v=rng.integers(4,size=4);ids=rng.permutation(4)
        if v[0]==v[1] or len(set(v))==4:continue
        w=ids,v,int(rng.integers(2)),int(rng.choice([a for a in range(4) if a not in v[:2]]))
        if key(w) in known|seen:continue
        seen.add(key(w));ns=names(rng)
        while banned.intersection(ns):ns=names(rng)
        def word():return ''.join(rng.choice(list(chars)) for chars in ('BCDFGHJKLMNPRSTVWZ','aeiou','bcdfghjklmnprstvwz','bcdfghjklmnprstvwz'))
        a,b=word(),word()
        while a==b:b=word()
        tail=''.join(rng.choice(list('abcdefghijklmnopqrstuvwxyz'),size=6))
        long.append((a[0]+tail,next(c for c in 'KQ' if c!=a[0])+tail))
        records.append((w,ns));pairs.append((a,b))
    return records,pairs,long
def load(seed,code):
    if code.startswith('c'):m=moremodel(seed,code[1:])
    else:m=prepare(seed,code)
    m.load_state_dict(torch.load(ROOT/f'{seed}-{code}.pt',weights_only=True));return m.eval()

@torch.inference_mode()
def run(job):
    seed,code=job;m=load(seed,code);data,short,long=cases()
    out={}
    for label,pairs in [('short',short),('long',long)]:
        for pos in ('near','far'):
            flags=[]
            for j in range(0,len(data),4):
                flags.extend(evaluate(m,'match',pos,data[j:j+4],pairs[j:j+4],True))
            out[label+'_'+pos]=flags
    sample=make_rows(data[0][0],data[0][1],long[0],0,'match','far')[0][0]
    x=s.old.ids([sample]);z=m(x);_,state=m(x[:,:54],carry=True)
    error=(m(x[:,54:],state=state)-z[:,54:]).abs().max().item()
    assert error<.002
    out['chunk_error']=error
    (ROOT/f'held-{seed}-{code}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:
        for code in ('000','011','101','111','201','211','c00','c01','c10','c11'):
            while not all((ROOT/f'dev-{s}-{code}.json').exists() for s in SEEDS):time.sleep(2)
            list(ex.map(run,[(s,code) for s in SEEDS]))
