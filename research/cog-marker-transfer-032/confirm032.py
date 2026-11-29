from train032 import *
import time
@lru_cache(None)
def unseen():
    records=second(32577,second()+third()+panel());seen=set();owners=set()
    for seed in SEEDS:
        for w,ns,*_ in training(seed+3200):seen.add(key(w));owners.update(ns)
    return [r for r in records if key(r[0]) not in seen and not owners.intersection(r[1])]
def choice():
    ds=[json.loads((ROOT/f'occupancy-{s}.json').read_text()) for s in SEEDS];scores={}
    for t in ds[0]:
        v=np.array([[d[t][k] for k in ('Log','Tag','Note')] for d in ds]).sum((0,2))
        scores[t]=[int(v[:,2].min()),int(v[:,2].sum()),int(v[:,1].sum())]
    return max(scores,key=scores.get),scores
@torch.inference_mode()
def run(job):
    seed,tag,occ=job;torch.set_num_threads(1);result={};kind,v=occ.split('-')
    for variant in ('parent','occupancy','trained','trained_occ'):
        m=model(seed)
        if variant.startswith('trained'):m.load_state_dict(torch.load(ROOT/f'fit-{seed}-{tag}.pt',weights_only=True))
        h=occupancy(m,float(v),kind) if variant in ('occupancy','trained_occ') else None
        try:
            result[variant]={k:evaluate(m,unseen(),k) for k in ('Log','Tag','Note','Memo','bare')}
            if h is None:
                result[variant]['freshC']=evaluate(m,third(),'Log')
            w,n,p=unseen()[0];text=change(make_rows(w,n,p,0,'match','far')[0][0],'Note')
            x=s.old.ids([text]);z=m(x);_,state=m(x[:,:46],carry=True);error=(m(x[:,46:],state=state)-z[:,46:]).abs().max().item()
            assert error<.002
            result[variant]['chunk_error']=error
        finally:
            if h:h.remove()
            altlayer.delta=native
    dump(f'confirmation-{seed}.json',result)
if __name__=='__main__':
    while not ((ROOT/'choice.json').exists() and all((ROOT/f'occupancy-{s}.json').exists() for s in SEEDS)):time.sleep(2)
    occ,scores=choice();dump('occ-choice.json',dict(best=occ,scores=scores))
    tag=json.loads((ROOT/'choice.json').read_text())['best']
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,[(s,tag,occ) for s in SEEDS]))
