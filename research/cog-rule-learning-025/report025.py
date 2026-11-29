"""Aggregate all test results, conditional paired differences and exact prose-loss accounting."""
from final025 import *

def read(path):
    return json.loads(path.read_text())
def stat(v):
    a=np.array(v,bool)
    return {'worlds':len(a),'strict':int(a.all((1,2,3)).sum()),'revised_all':int(a[:,:,:,0].all((1,2)).sum()),
            'reversals':int(a[:,:,:,0].all(2).sum()),'others':int(a[:,:,:,1:].all((1,2,3)).sum())}
def results():
    out={}
    for prefix in ('test','adapt','robust'):
        arms={}
        for p in sorted(ROOT.glob(prefix+'-*.json')):
            _,seed,rest=p.stem.split('-',2);tag=rest.replace(seed+'-','')
            arms.setdefault(tag,{})[seed]={k:stat(v) for k,v in read(p).items() if k in ('near','far','near_known','near_novel','far_known','far_novel')}
        out[prefix]=arms
    out['vocab']={}
    for p in sorted(ROOT.glob('vocab-*.json')):
        _,seed,rest=p.stem.split('-',2)
        out['vocab'].setdefault(rest.replace(seed+'-',''),{})[seed]=np.array(read(p)).mean(0).tolist()
    best=read(ROOT/'long-selection.json')['selected']
    out['checks']={}
    for p in sorted(ROOT.glob('checks-*.json')):
        _,seed,tag=p.stem.split('-',2)
        if tag not in (best,'parent'):continue
        data=read(p)
        record={label:stat(data[label]) for label in ('first','middle','last')}
        for pos,load in itertools.product(('near','far'),('facts','spaces','none')):
            k=pos+'_'+load;a=np.array(data[k],bool)
            record[k]={'reversals':int(a.all(2).sum()),'revised_all':int(a.all((1,2)).sum())}
        out['checks'].setdefault(tag,{})[seed]=record
    out['train_episodes']={}
    for seed in SEEDS:
        rows=training(seed);out['train_episodes'][seed]={str(n):{'distinct_structures':len({key(w) for w,*_ in rows[:n]}),'distinct_render_inputs':len({(key(w),tuple(ns),tuple(p)) for w,ns,p,*_ in rows[:n]})} for n in (96,736)}
    out['selected']=best
    (ROOT/'summary.json').write_text(json.dumps(out,indent=2))
    return out

def show(out):
    for section in ('test','robust','adapt'):
        print(section)
        for tag,by in out[section].items():
            if len(by)!=3: print('INCOMPLETE',tag);continue
            ks=next(iter(by.values()))
            print(tag,{k:tuple(sum(v[k][m] for v in by.values()) for m in ('strict','reversals')) for k in ks})
    print('vocab', {k:np.mean(list(by.values()),axis=0).round(3).tolist() for k,by in out['vocab'].items()})
    print('checks',{a:{k:sum(r[k]['reversals'] for r in by.values()) for k in next(iter(by.values()))} for a,by in out['checks'].items()})
if __name__=='__main__':show(results())
