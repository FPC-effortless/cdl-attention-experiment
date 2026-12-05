from pathlib import Path
import json
import numpy as np

ARMS=('gold','distill','shuffled')
SEEDS=(107,113,127)
KEYS=('F1','precision','recall','cross_sentence_recall')
def count(rows):
    out=[]
    for d in rows:
        p={tuple(i[:3]) for i in d['predictions']}
        g={tuple(i) for i in d['gold']}
        c={tuple(i) for i in d['cross']}
        out.append([len(p&g),len(p),len(g),len(p&c),len(c)])
    return np.array(out)
def scores(a):
    tp,p,g,c,x=a.sum(axis=-2).transpose(2,0,1)
    v=np.array([2*tp/(p+g),tp/np.maximum(1,p),tp/g,c/x])
    return v.transpose(1,2,0)
def main():
    rows=[[json.loads(Path(f'{a}-{s}.predictions.json').read_text()) for s in SEEDS] for a in ARMS]
    for arr in rows:
        for fit in arr:
            assert len(fit)==100
            assert all((d['title'],d['gold'],d['cross'])==(q['title'],q['gold'],q['cross']) for d,q in zip(fit,rows[0][0]))
    counts=np.array([[count(r) for r in fit] for fit in rows]);m=scores(counts).mean(axis=1)
    rng=np.random.default_rng(278)
    diffs=[]
    for _ in range(5000):
        k=rng.integers(0,100,100)
        s=scores(counts[:,:,k,:]).mean(axis=1)
        diffs.append(s[1]-s[[0,2]])
    diff={}
    for a,idx,i in [('gold',0,0),('shuffled',1,2)]:
        diff[a]={k:dict(delta=float((m[1]-m[i])[j]),paired95=list(np.quantile(np.array(diffs)[:,idx,j],[.025,.975]))) for j,k in enumerate(KEYS)}
    d=diff['gold']
    pass_gate=d['cross_sentence_recall']['delta']>=.01 and d['cross_sentence_recall']['paired95'][0]>0 and d['F1']['delta']>=-.01
    result=dict(arms={a:dict(zip(KEYS,p)) for a,p in zip(ARMS,m)},distill_minus=diff,
                registered_gate_passed=bool(pass_gate),docs=100)
    Path('RESULTS.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
