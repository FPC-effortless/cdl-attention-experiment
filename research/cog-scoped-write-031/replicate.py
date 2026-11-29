"""Locked winners on a second panel with fresh owners and a changed assertion tag."""
from fit031 import *
import study031 as core
import time
def second(seed_value=31689,exclude=()):
    fit,dev,first=panels()
    banned={x for w,n,p in fit+dev+first for x in n};old={key(w) for w,n,p in fit+dev+first}
    for seed in SEEDS:
        for shift,lim in ((0,736),(901,160),(2600,128),(2700,320),(2800,448),(2900,256),(3100,736)):
            for w,n,*_ in training(seed+shift)[:lim]:old.add(key(w));banned.update(n)
    for w,n in sealed()[0]+cases()[0]:old.add(key(w));banned.update(n)
    for w,n,p in exclude:old.add(key(w));banned.update(n)
    rng=np.random.default_rng(seed_value);out=[]
    while len(out)<48:
        ids=rng.permutation(4);v=rng.integers(4,size=4)
        if v[0]==v[1] or len(set(v))==4:continue
        w=ids,v,int(rng.integers(2)),int(rng.choice([i for i in range(4) if i not in v[:2]]));n=names(rng)
        if key(w) in old or banned.intersection(n):continue
        banned.update(n);old.add(key(w));out.append((w,n,words(rng,7,'first')))
    return out
@torch.inference_mode()
def test(seed):
    fit,_,_=panels();test=second();res={}
    best=json.loads((ROOT/'fit-choice.json').read_text())['best']
    frozen=json.loads((ROOT/'choice.json').read_text())['best']
    for tag in ('baseline','frozen',best):
        m=winner_model(seed,'prefix');coef=scope_fit(m,fit)
        if tag=='baseline':a,b=0,0
        elif tag=='frozen':a,b=map(float,frozen.split(','))
        else:
            a,_=map(int,best.split('-'));b=0
            m.load_state_dict(torch.load(ROOT/f'update-{seed}-{best}.pt',weights_only=True),strict=False)
        h=install(m,coef,a,b)
        try:
            for token in ('Log','Note'):
                res[tag+'_'+token]=evaluate(m,test,token).tolist()
            w,n,p=test[0];sample=make_rows(w,n,p,0,'match','far')[0][0];x=s.old.ids([sample]);z=m(x)
            diffs=[]
            for cut in (9,46,79):
                _,state=m(x[:,:cut],carry=True);diffs.append((m(x[:,cut:],state=state)-z[:,cut:]).abs().max().item())
            assert max(diffs)<.002
            res[tag+'_chunk']=max(diffs)
        finally:
            altlayer.delta=native
            if h:h.remove()
    (ROOT/f'replicate-{seed}.json').write_text(json.dumps(res))
if __name__=='__main__':
    torch.set_num_threads(1)
    while not (ROOT/'fit-choice.json').exists():time.sleep(1)
    with ProcessPoolExecutor(3) as ex:list(ex.map(test,SEEDS))
