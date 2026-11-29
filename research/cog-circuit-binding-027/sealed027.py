"""Evaluate a common, fully unseen roster for all models, leaving the earlier pilot intact."""
import binding027 as b
import calibrate027 as c
import oracle027 as o
import collision027 as col
import study027 as st
from binding027 import *
from functools import lru_cache
DEST=ROOT/'sealed'
original=b.held
@lru_cache(None)
def fresh():
    records,pairs,similar=original()
    unseen_block={n for seed in SEEDS for shift,limit in ((0,736),(901,160),(2600,128),(2700,320)) for _,ns,*_ in training(seed+shift)[:limit] for n in ns}
    rng=np.random.default_rng(27551);new=[]
    for w,ns in records:
        while unseen_block.intersection(ns):ns=names(rng)
        new.append((w,ns))
    return new,pairs,similar

def get_model(seed,tag):
    m=model(seed,'011' if tag.startswith('aux') else tag)
    m.load_state_dict(torch.load(ROOT/f'{seed}-{tag}.pt',weights_only=True));return m.eval()

def setup():
    for module in (b,c,o,col):module.held=fresh;module.ROOT=DEST
    b.restore=get_model;col.restore=get_model

def job(t):
    kind,seed,tag=t
    setup()
    if kind=='held':b.run((seed,tag))
    elif kind=='oracle':o.run_oracle((seed,tag))
    else:col.collision((seed,tag))

if __name__=='__main__':
    torch.set_num_threads(1);DEST.mkdir(exist_ok=True)
    for file in ROOT.glob('*.pt'):
        path=DEST/file.name
        if not path.exists():path.symlink_to(file)
    tags=('native','001','111','110','aux00','aux01','aux10','aux11')
    jobs=list(itertools.product(('held',),SEEDS,tags))+list(itertools.product(('oracle',),SEEDS,('aux00','aux11')))+list(itertools.product(('collision',),SEEDS,('000','100','011','111')))
    with ProcessPoolExecutor(3) as ex:list(ex.map(job,jobs))
