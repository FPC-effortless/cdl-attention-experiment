"""Repeat the COG-035 comparison on Fresh C and new owners and headers."""
from bridge import *
from scope035 import measure,third

def new_worlds():
    known=read(PRE/'fresh.json')+read(OLD/'last-panel.json')+read(OLD/'confirm.json')
    excluded={panels033.key(w) for w,n,p in known}
    used={v for w,n,p in known for v in n+p}
    for seed in SEEDS:
        for w,n,*_ in training(seed+38800):
            excluded.add(panels033.key(w))
            used.update(n)
        for batch in examples(seed):
            for t,_ in batch:used.add(t.split()[1].strip('.'))
    names=[''.join(x) for x in itertools.product('ABCDEFGHIJKLMNOPQRSTUVWXYZ','abcdefghijklmnopqrstuvwxyz','abcdefghijklmnopqrstuvwxyz') if ''.join(x) not in used]
    rng=np.random.default_rng(388088)
    rng.shuffle(names)
    ds=[]
    while len(ds)<48:
        perm=rng.permutation(4).tolist()
        vals=rng.integers(4,size=4).tolist()
        if vals[0]==vals[1] or len(set(vals))==4:continue
        w=(perm,vals,int(rng.integers(2)),int(rng.choice([j for j in range(4) if j not in vals[:2]])))
        if panels033.key(w) in excluded:continue
        p=panels033.words(rng,7,'first')
        if used.intersection(p):continue
        excluded.add(panels033.key(w));used.update(p)
        ds.append((w,[names.pop() for _ in range(4)],p))
    save('extra-worlds.json',ds)
    return ds

def check(job):
    seed,p=job
    torch.set_num_threads(1)
    m=build(seed,35,p or 8)
    if p:
        pars=torch.load(P/f'byte-{seed}-35-{p}.pt',weights_only=True)
        assert set(pars)=={k for k,v in m.named_parameters() if v.requires_grad}
        m.load_state_dict(pars,strict=False)
    ds=read(P/'extra-worlds.json')
    result={mark:measure(m,jobs(ds,mark,'ordinary'),len(ds)) for mark in ('Station log','Filed notice')}
    fc=third()
    result['Fresh C']=measure(m,jobs(fc,'Log','FreshC'),len(fc))
    save(f'bytecheck-{seed}-{p}.json',result)

if __name__=='__main__':
    new_worlds()
    with ProcessPoolExecutor(3) as ex:list(ex.map(check,itertools.product(SEEDS,(0,8,32))))
