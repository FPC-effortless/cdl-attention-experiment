"""Factor native write-bias reopening and address alignment after the first screen."""
from repair import *
import repair
def initialize(seed,mode):
    m=s.setup(seed,False)
    p=m.parent
    with torch.no_grad():
        xs=s.old.ids([f"Log: {n}:{d}" for n in s.NAMES for d in range(4)])
        h,_,ax=p.local(xs,p.core.emb)
        l=p.core.blocks[0]
        u=l.norm(h)[:,-1]
        if mode:
            # Adjust the existing bias once. Never force the role or gate at inference.
            shift=(2.-l.write(u).median()).clamp_min(0)
            l.write.bias.add_(shift)
    return m
def worker(args):
    seed,mode,align=args
    idx=8+mode*2+align
    original=s.setup
    # fit() always loads the same original native checkpoint. Restore after this job.
    m=initialize(seed,mode)
    s.setup=lambda seed,gate:m
    try:
        while len(CONFIG)<=idx:CONFIG.append(None)
        CONFIG[idx]=(True,True,bool(align))
        result=fit((seed,idx,256))
    finally:s.setup=original
    return result
if __name__=="__main__":
    torch.set_num_threads(1)
    repair.CORP=s.old.load_corpus("trace_corpus")
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(worker,[(seed,mode,align) for seed in s.SEEDS for mode,align in itertools.product(range(2),repeat=2)]))
        winner=ranked(256,range(8,12))[0]
        (ROOT/"gate-selection.json").write_text(json.dumps({"winner":winner}))
        list(pool.map(audit,[(seed,i) for i in range(8,12) for seed in s.SEEDS]))
