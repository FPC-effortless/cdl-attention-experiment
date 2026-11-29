"""Follow-up after the primary test: interpolate existing updates, then test a new panel."""
from replicate import *
import inspect
GRID_MIX=[(tag,mix,scope) for tag in ('1-0','1-1') for mix in (.25,.5,.75) for scope in (0,.25,.5)]
@torch.inference_mode()
def runmix(job):
    seed,phase,settings=job;fit,dev,first=panels();records=dev
    if phase=='test':
        records=third()
    m=winner_model(seed,'prefix');coef=scope_fit(m,fit)
    weights={k:torch.load(ROOT/f'update-{seed}-{k}.pt',weights_only=True) for k in ('0-1','1-0','1-1')}
    res={}
    if phase=='test':res['baseline']=evaluate(m,records).tolist()
    for tag,t,a in settings:
        mix={k:torch.lerp(v,weights[tag][k],t) for k,v in weights['0-1'].items()}
        m.load_state_dict(mix,strict=False);h=install(m,coef,a,0)
        try:res[f'{tag}/{t}/{a}']=evaluate(m,records).tolist()
        finally:
            if h:h.remove()
    (ROOT/f'mix{phase}-{seed}.json').write_text(json.dumps(res))
def third():
    prev=second()
    return second(seed_value=31777,exclude=prev)
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(3) as ex:
        list(ex.map(runmix,[(s,'dev',GRID_MIX) for s in SEEDS]))
        d=agg('mixdev');base=agg('dev')['0,0'].sum((0,1))
        def score(tag):
            diff=(d[tag].sum((0,1))-base)/np.array([288,72,36])
            return (float(diff.min()),float(diff[-1]),float(diff[1]))
        best=max(d,key=score);tag,t,a=best.split('/')
        (ROOT/'mix-choice.json').write_text(json.dumps(dict(best=best,score=score(best))))
        list(ex.map(runmix,[(s,'test',[(tag,float(t),float(a))]) for s in SEEDS]))
