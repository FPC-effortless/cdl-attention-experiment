"""Independent repeated-value worlds. Control spelling width and test several unseen source pairs."""
from study023 import *
from disjoint import BLOCK

def new_panel():
    rng=np.random.default_rng(230914)
    ws,ns,seen=[],[],set()
    while len(ws)<96:
        ids=rng.permutation(4)
        values=rng.integers(0,4,size=4)
        if values[0]==values[1] or len(set(values))==4:continue
        target=int(rng.integers(2))
        new=int(rng.choice([v for v in range(4) if v not in values[:2]]))
        w=(ids,values,target,new)
        if key(w) in seen:continue
        seen.add(key(w));ws.append(w)
        # A final letter combination allowed in training; reject actual spelling overlaps below.
        ns.append(names(rng))
    oldws,oldnames=panel()
    held={key(w) for w in oldws}
    forbidden=set(itertools.chain.from_iterable(oldnames))
    used=set(BLOCK)
    for seed in SEEDS:
        train=np.random.default_rng(seed+23000)
        for _ in range(96):
            w=worlds(1,train)[0]
            while key(w) in held:w=worlds(1,train)[0]
            roster=names(train)
            while forbidden.intersection(roster):roster=names(train)
            used.update(roster)
            train.random();train.integers(len(TRAIN))
        train=np.random.default_rng(22401+seed)
        for _ in range(256):
            worlds(1,train)
            if train.random()<.6:used.update(names(train))
            train.random()
    for i in range(len(ns)):
        while used.intersection(ns[i]):ns[i]=names(rng)
    return ws,ns

def test(job):
    seed,arm=job
    m=restore(seed,'owner','ctx-{}-owner-2')
    if arm!='parent':m.load_state_dict(torch.load(HERE/f'{seed}-{arm}.pt',weights_only=True))
    ws,ns=new_panel()
    PANEL.update({'unseen_a':('Proof','Fable'),'unseen_b':('Truth','Story'),
                  'unseen_c':('Valid','Bogus'),'unseen_d':('Evidence','Hearsay'),
                  'same_label':('Proof','Proof')})
    score(m,'ind-'+str(seed)+'-'+arm,ws,ns,('original','trained_alternate','unseen_a','unseen_b','unseen_c','unseen_d','same_label','nonce'))

if __name__=='__main__':
    torch.set_num_threads(1)
    scores=json.loads((HERE/'selection.json').read_text())
    winner=max(scores,key=scores.get)
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(test,[(seed,arm) for arm in dict.fromkeys(('parent','0-0-0',winner)) for seed in SEEDS]))
