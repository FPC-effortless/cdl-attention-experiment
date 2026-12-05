"""Paired document bootstrap for MiniLM vs endpoint-only COG on DWIE."""
import json
from pathlib import Path
import numpy as np
SEEDS=(107,113,127)
BASE=Path('../cog-real-relations-002/dwie-benchmark/cog-real-relations-002')
def count(rows):
    out=[]
    for d in rows:
        p={tuple(i[:3]) for i in d['predictions']}
        g={tuple(i) for i in d['gold']}
        c={tuple(i) for i in d['cross']}
        out.append([len(p&g),len(p),len(g),len(p&c),len(c)])
    return np.array(out)
def metrics(a):
    tp,pred,gold,cross,cross_gold=a.sum(-2).transpose(2,0,1)
    return np.array([2*tp/(pred+gold),tp/np.maximum(pred,1),tp/gold,cross/cross_gold]).transpose(1,2,0)
def main():
    ours=[json.loads(Path(f'test-{s}.json').read_text()) for s in SEEDS]
    cog=[json.loads((BASE/f'endpoints-{s}.predictions.json').read_text()) for s in SEEDS]
    titles=[d['title'] for d in ours[0]]
    assert len(titles)==100 and len(set(titles))==100
    assert all([d['title'] for d in rows]==titles for a in (ours,cog) for rows in a)
    for i in range(len(titles)):
        for k in ('gold','cross'):
            sets=[{tuple(x) for x in row[i][k]} for arms in (ours,cog) for row in arms]
            assert all(v==sets[0] for v in sets)
    raw=np.array([[count(r) for r in a] for a in (ours,cog)])
    each=metrics(raw);means=each.mean(1)
    rng=np.random.default_rng(2271)
    boot=[]
    for _ in range(5000):
        j=rng.integers(0,len(titles),size=len(titles))
        z=metrics(raw[:,:,j,:]).mean(1);boot.append(z[0]-z[1])
    names=('F1','precision','recall','cross_sentence_recall')
    out={'test_documents':len(titles),'metric_order':names,
        'means':{a:dict(zip(names,row)) for a,row in zip(('minilm','cog-endpoints'),means)},
        'per_seed':{a:{s:dict(zip(names,row)) for s,row in zip(SEEDS,z)} for a,z in zip(('minilm','cog-endpoints'),each)},
        'minilm_minus_cog':{k:dict(gap=float((means[0]-means[1])[i]),paired95=list(np.quantile(np.array(boot)[:,i],[.025,.975]))) for i,k in enumerate(names)}}
    out['proposal_recall_ceiling']=float(np.mean([sum(d['gold_in_proposals'] for d in rows)/sum(len(d['gold']) for d in rows) for rows in ours]))
    Path('COMPARISON.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
