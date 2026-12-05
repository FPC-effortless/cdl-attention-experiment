from pathlib import Path
import json
import numpy as np
ARMS=['base','endpoints','near','far']
SEEDS=[107,113,127]
def count(rows):
    ans=[]
    for r in rows:
        p={tuple(x[:3]) for x in r['predictions']};g={tuple(x) for x in r['gold']};c={tuple(x) for x in r['cross']}
        ans.append([len(p&g),len(p),len(g),len(p&c),len(c)])
    return np.array(ans)
def measure(tab):
    tp,pr,go,c,cg=tab.sum(axis=-2).transpose(2,0,1)
    return np.array([2*tp/(pr+go),tp/np.maximum(1,pr),tp/go,c/cg]).transpose(1,2,0)
def main():
    fits={s:json.loads(Path(f'fit-{s}.json').read_text()) for s in SEEDS}
    raw=[[json.loads(Path(f'{a}-{s}.predictions.json').read_text()) for s in SEEDS] for a in ARMS]
    titles=[d['title'] for d in raw[0][0]]
    assert all([d['title'] for d in rows]==titles for arm in raw for rows in arm)
    counts=np.array([[count(rows) for rows in arm] for arm in raw])
    # This is the previously used benchmark; intervals quantify document sampling,
    # not independent replication or training-seed uncertainty.
    rng=np.random.default_rng(963)
    p=measure(counts)
    m=p.mean(axis=1)
    gaps=[]
    for _ in range(4000):
        j=rng.integers(0,len(titles),size=len(titles))
        e=measure(counts[:,:,j,:]).mean(axis=1)
        gaps.append(e[2]-e[[0,1,3]])
    keys=('F1','precision','recall','disjoint_sentence_recall')
    # Verify frozen baseline was recovered; tiny numerical changes are harmless.
    for i,seed in enumerate(SEEDS):
        prior=json.loads(Path(f'../cog-real-relations/local-{seed}.json').read_text())
        assert abs(float(p[0,i,0])-prior['test']['F1'])<.0021
    result={'documents':len(titles),'fits':fits,'means':{a:dict(zip(keys,x)) for a,x in zip(ARMS,m)},
            'near_minus':{a:{k:{'difference':float((m[2]-m[j])[i]),'95_pct':list(np.quantile(np.array(gaps)[:,idx,i],[.025,.975]))} for i,k in enumerate(keys)} for idx,(j,a) in enumerate([(0,'base'),(1,'endpoints'),(3,'far')])}}
    Path('RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['means'],indent=2));print(json.dumps(result['near_minus'],indent=2))
if __name__=='__main__':main()
