import hashlib,json
from pathlib import Path
import numpy as np

arms=('local','attention')
seeds=(107,113,127)

def get(arm,seed):
    pre=f'{arm}-{seed}'
    return [json.loads(Path(pre+s+'.json').read_text()) for s in ('','.predictions')]

def stats(rows):
    vals=[]
    for row in rows:
        pred={tuple(x[:3]) for x in row['predictions']}
        gold={tuple(x) for x in row['gold']}
        cross={tuple(x) for x in row['cross']}
        vals.append([len(pred&gold),len(pred),len(gold),len(pred&cross),len(cross),row['gold_in_proposals']])
    return np.array(vals)

def main():
    parsed=[[get(a,s) for s in seeds] for a in arms]
    titles=[r['title'] for r in parsed[0][0][1]]
    assert all([r['title'] for r in p]==titles for arm in parsed for _,p in arm)
    series=np.array([[stats(p) for _,p in arm] for arm in parsed])
    def compare(z):
        m,n,g,c,cg,pr=z.sum(axis=-2).transpose(2,0,1)
        return np.array([2*m/(n+g),m/n,m/g,c/cg,(m-c)/(g-cg),pr/g]).transpose(1,2,0)
    names=['F1','precision','recall','noncooccurring_entity_recall','cooccurring_entity_recall','proposal_recall_ceiling']
    points=compare(series);means=points.mean(axis=1)
    rng=np.random.default_rng(372)
    gaps=[]
    for _ in range(4000):
        e=compare(series[:,:,rng.integers(0,len(titles),size=len(titles)),:]).mean(axis=1)
        gaps.append(e[0]-e[1])
    fits=[[m for m,p in arm] for arm in parsed]
    summary={'documents':len(titles),'fits':fits,'means':{a:dict(zip(names,x)) for a,x in zip(arms,means)},
          'seed_metrics':{a:[dict(zip(names,x)) for x in row] for a,row in zip(arms,points)},
          'local_minus_attention':{k:{'delta':float((means[0]-means[1])[i]),'document_bootstrap_95':list(np.quantile(np.array(gaps)[:,i],[.025,.975]))} for i,k in enumerate(names)},
          'data_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('upstream/dataset').glob('*_re.json'))}}
    print(json.dumps(summary,indent=2))
    Path('RESULTS.json').write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':main()
