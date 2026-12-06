"""Independently verify all 5 exact scores and article-paired target effects."""
import hashlib, json, math, random, statistics, sys
from pathlib import Path
names=('cog-1800','attention-1800','cog-2400','attention-2400','gpt2')
keys=('full','foil','local')
panel='cf5d3f376603faffcb21540cb580c10b2ae2f720ae06ad4c9a87993e707739b3'
root=Path(sys.argv[1])
res={}
for n in names:
    r=json.loads((root/f'{n}.json').read_text())
    rows=r['rows']; ids=[x['id'] for x in rows]
    assert len(set(ids))==len(ids)==256 and hashlib.sha256(''.join(ids).encode()).hexdigest()==panel
    assert all(set(x['scores'])==set(keys) for x in rows)
    exact={k:sum(x['scores'][k]['exact'] for x in rows) for k in keys}
    assert exact==r['exact']
    rec={'exact':exact}
    if n!='gpt2':
        assert all(all(x['scores'][k]['n_bytes']==x['scores']['full']['n_bytes'] and math.isfinite(x['scores'][k]['nll_nat']) for k in keys) for x in rows)
        total=sum(x['scores']['full']['n_bytes'] for x in rows)
        bp={k:sum(x['scores'][k]['nll_nat'] for x in rows)/(math.log(2)*total) for k in keys}
        assert all(abs(bp[k]-r['bits_per_target_byte'][k])<1e-10 for k in keys)
        rec.update(bpb=bp,foil_minus_full=bp['foil']-bp['full'],full_beats_foil=sum(x['scores']['full']['nll_nat']<x['scores']['foil']['nll_nat'] for x in rows))
    else:
        assert r['positive_control'] and exact['full']>=10 and exact['full']-exact['foil']>=13
    res[n]=rec
print(json.dumps(res,indent=2))
