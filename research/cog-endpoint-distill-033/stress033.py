"""Report transfer along shifted rule position, rule spelling, and source geometry."""
from boundary033 import *
import marker032 as core
from guard033 import Guard
import time
def build(seed,tag):
    if tag=='parent':return model(seed)
    if tag=='broad':
        from candidate032 import load_candidate032
        return load_candidate032(seed)
    if tag.startswith('bound_'):return load_bound(seed,tag)
    if tag.startswith('guard:'):return Guard(seed,json.loads((ROOT/'bchoice.json').read_text())['best'],float(tag.split(':')[1]))
    return load(seed,tag)
@torch.inference_mode()
def run(job):
    seed,tag=job;torch.set_num_threads(1);m=build(seed,tag);out={}
    original=core.make_rows;change0=core.change
    for case in ('near','Hint','masked_rule','wide','four','nine','mixed','switch'):
        records=data(1)[:24];rng=np.random.default_rng(33812)
        if case in ('four','nine','wide'):
            records=[(w,n,words(rng,{'four':4,'nine':9,'wide':7}[case],'wide' if case=='wide' else 'first')) for w,n,p in records]
        def render(w,n,p,src,kind,position):
            r=original(w,n,p,src,kind,'near' if case=='near' else position)
            if case=='switch':
                r=[('Rule: '+p[1-p.index(t.split()[1][:-1])]+'. '+t,y) for t,y in r]
            return r
        def change_case(t,mark):
            if case=='mixed':
                labels=iter(('Note','Memo','Item','Desk'));return re.sub('Log:',lambda m:next(labels)+':',t)
            t=change0(t,'Note')
            if case=='Hint':return t.replace('Rule:','Hint:')
            if case=='masked_rule':return re.sub(r'Rule: [A-Za-z]+\.',lambda m:' '*len(m.group()),t)
            return t
        try:
            core.make_rows=render;core.change=change_case;out[case]=evaluate(m,records,'Note')
        finally:core.make_rows=original;core.change=change0
    dump(f'stress-{seed}-{tag}.json',out)
if __name__=='__main__':
    while not (ROOT/'bchoice.json').exists():time.sleep(1)
    t=json.loads((ROOT/'bchoice.json').read_text())['best'];_,ctx,_,thr=t.split('_')
    with ProcessPoolExecutor(3) as ex:
        for tag in ('parent','broad',t,f'bound_{ctx}_2_{thr}'):
            list(ex.map(run,[(s,tag) for s in SEEDS]))
