"""Select across the complete long-budget comparison using development outcomes alone."""
from robust025 import *

def choose():
    candidates=[('000','fresh'),('000','replay'),('110','fresh'),('110','replay'),('111','fresh')]
    scores={}
    for code,mode in candidates:
        files=[ROOT/f'long-{seed}-{code}-{mode}-640.json' for seed in SEEDS]
        if not all(p.exists() for p in files):return None
        counts=[np.asarray(json.loads(p.read_text())[k],bool) for p in files for k in ('near_novel','far_novel')]
        scores[code+'-'+mode]=[int(sum(a.all((1,2,3)).sum() for a in counts)),int(sum(a[:,:,:,0].all((1,2)).sum() for a in counts)),int(sum(a[:,:,:,0].all(2).sum() for a in counts))]
    best=max(scores,key=scores.get)
    (ROOT/'long-selection.json').write_text(json.dumps({'scores':scores,'selected':best}))
    arm,mode=best.split('-')
    return tuple(map(int,arm)),mode

if __name__=='__main__':
    torch.set_num_threads(1)
    best=choose()
    while best is None:time.sleep(5);best=choose()
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(check,[(seed,*best) for seed in SEEDS]))
        list(pool.map(run,[(seed,*best,0) for seed in SEEDS]))
