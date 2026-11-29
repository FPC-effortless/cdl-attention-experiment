"""Test unseen value assignments where multiple people may share a digit."""
from qualify22 import *
@torch.inference_mode()
def run(job):
    seed,start,tag=job;m=restore(seed,start,tag);rng=np.random.default_rng(22327);world=[];ns=[]
    while len(world)<128:
        v=rng.integers(4,size=4)
        if len(set(v))==4 or v[0]==v[1]:continue
        t=int(rng.integers(2));new=int(rng.choice([x for x in range(4) if x not in v[:2]]))
        world.append((rng.permutation(4),v,t,new));ns.append(names(rng))
    out={}
    for condition in ('known','new'):
        groups=[sum([render(w,s.NAMES if condition=='known' else n,'facts',r) for r in ('File','Tale')],[]) for w,n in zip(world,ns)]
        flags=[]
        for j in range(0,len(groups),12):
            z,y=s.old.forward(m,sum(groups[j:j+12],[]));flags+=(z.argmax(1)==y).reshape(-1,8).int().tolist()
        out[condition]=flags
    (ROOT/f'repeat-{seed}-{start}-{tag.format(seed)}.json').write_text(json.dumps(out,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    while not (ROOT/'confirm-selection.json').exists():time.sleep(2)
    win=json.loads((ROOT/'confirm-selection.json').read_text())['winners']
    with ProcessPoolExecutor(3) as ex:list(ex.map(run,[(seed,start,t) for start,best in win.items() for t in sorted(set(['parent',best,'ctx-{}-'+start+'-0'])) for seed in SEEDS]))
