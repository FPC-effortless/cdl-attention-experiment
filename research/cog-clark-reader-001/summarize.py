"""Fixed-seed descriptive analysis; bootstrap by topic question, not snapshots."""
import collections as C,json,random,statistics as S
from pathlib import Path
p=Path('evidence'); raw=json.loads((p/'RESULTS.json').read_text()); out={}
for mode in ('rank1','max_margin'):
    pool={a:[] for a in ('liquid','gru')}
    for a in pool:
        for seed in ('17','29','43'):
            pool[a].append([json.loads(x) for x in (p/f'pred-{a}-{seed}-{mode}.jsonl').read_text().splitlines()])
    r=pool['liquid'][0]; jj=[i for i,x in enumerate(r) if x['kind']=='changed' and x['before'] is not None]
    assert all([(x['q'],x['cut'],x['before']) for x in li]==[(x['q'],x['cut'],x['before']) for x in r] for ls in pool.values() for li in ls)
    base={}
    for a,rr in pool.items():
        base[a]={
            'changed_em': [sum(x['em'] for x in z if x['kind']=='changed') for z in rr],
            'stable_em': [sum(x['em'] for x in z if x['kind']=='stable') for z in rr],
            'paired_changed_both': [sum(z[i]['em'] and z[z[i]['before']]['em'] for i in jj) for z in rr],
            'paired_changed_before': [sum(z[z[i]['before']]['em'] for i in jj) for z in rr],
            'paired_changed_stale': [sum(z[i]['stale'] for i in jj) for z in rr]
        }
    dif=C.defaultdict(list)
    for i in jj:
        j=r[i]['before']
        dif[r[i]['q']].append(S.mean(int(a[i]['em'] and a[j]['em'])-int(b[i]['em'] and b[j]['em']) for a,b in zip(pool['liquid'],pool['gru'])))
    v=[(sum(x),len(x)) for x in dif.values()]
    rng=random.Random(217);samples=[]
    for _ in range(4000):
        t=rng.choices(v,k=len(v));samples.append(sum(n for n,_ in t)/sum(d for _,d in t))
    samples.sort()
    out[mode]=dict(n_pairs=len(jj),n_clustered_questions=len(v),n_pairs_both_literal_top5=sum(r[i]['literal'] and r[r[i]['before']]['literal'] for i in jj),n_pairs_both_annotated_articles_top5=sum(r[i]['rank5'] and r[r[i]['before']]['rank5'] for i in jj),paired_both_cog_minus_gru_ci95=[samples[100],samples[3899]],arms=base)
print(json.dumps(out,indent=2))
