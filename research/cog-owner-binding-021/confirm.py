"""Independent spelling draws, controlled near collisions, and four-person transfer."""
from owners import *
import transfer
from stress import audit
def random_test(m):
    out={};m.eval()
    with torch.inference_mode():
        for mode in ('random','first_only','middle_only','last_only','anagram'):
            rng=np.random.default_rng(21217)
            flags=[];pairs=[]
            while len(pairs)<240:
                a,b=roster(rng,True)
                if mode.endswith('only'):
                    pos=('first_only','middle_only','last_only').index(mode);b=a[:pos]+b[pos]+a[pos+1:]
                if mode=='anagram':b=a[0]+a[2]+a[1]
                if a==b or b in BLOCK:continue
                pairs.append((a,b,*rng.choice(4,2,replace=False)))
            for j in range(0,len(pairs),12):
                rows=sum([quartet(*p) for p in pairs[j:j+12]],[])
                z,y=s.old.forward(m,rows);flags.extend((z.argmax(1)==y).reshape(-1,4).int().tolist())
            out[mode]=flags
    return out
def evaluate(job):
    seed,tag=job;m=start(seed)
    if tag!='parent':m.load_state_dict(torch.load(ROOT/(tag+'.pt'),weights_only=True))
    data=dict(stress=audit(m),random=random_test(m))
    (ROOT/f'confirm-{seed}-{tag}.json').write_text(json.dumps(data))
    orig=s.setup
    try:
        s.setup=lambda *args:m;transfer.ROOT=ROOT/f'joint-{tag}';transfer.ROOT.mkdir(exist_ok=True)
        transfer.run((seed,-1))
    finally:s.setup=orig
def choose():
    choices=[f'{{}}-{a}-{d}' for a,d in json.loads((ROOT/'selection.json').read_text())['finalists']]
    choices += ['prime-{}-'+m for m in ('tune','freeze','none','shuffle')]
    choices += ['value-{}-'+m for m in ('binding','control','position')]
    choices += ['hard-{}-'+m for m in ('calibrated','native')]
    scores={}
    for tag in choices:
        ds=[]
        for seed in s.SEEDS:
            t=tag.format(seed);p=ROOT/(t+'.json' if t.startswith(('prime','value','hard')) else 'run-'+t+'-320.json')
            d=json.loads(p.read_text());ds.append(d['history'][-1][0] if 'history' in d else sum(all(row) for row in d['dev']))
        scores[tag]=ds
    # Use only development strict counts; weakest-seed performance breaks ties.
    best=max(choices,key=lambda t:(sum(scores[t]),min(scores[t])))
    (ROOT/'confirmation-selection.json').write_text(json.dumps(dict(scores=scores,best=best)))
    return best
if __name__=='__main__':
    torch.set_num_threads(1)
    tags=sys.argv[1:] or [choose()]
    with ProcessPoolExecutor(4) as ex:list(ex.map(evaluate,[(seed,t.format(seed)) for t in tags for seed in s.SEEDS]))
