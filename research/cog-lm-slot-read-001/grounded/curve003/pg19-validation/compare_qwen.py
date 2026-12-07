import json, math, hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
load=lambda p:json.loads((here/p).read_bytes())
base=load('SUMMARY.json')
a=load('overlap-audit.json')
b=load('overlap-prior-extra.json')
cases=load('pg19-validation-panel.json')
q=load('qwen-positive-control.json')
assert base['panel_sha256']==a['panel_sha256']==b['panel_sha256']==q['panel_sha256']
excluded={book for audit in (a,b) for s in audit['sources'].values() for book,_ in s['matches']}
ids={row['book_id'] for row in cases}-excluded
r={(row['book_id'],row['arm']):row['exact'] for row in q['per_book'] if row['book_id'] in ids}
arms=('original','unrelated','local')
assert len(ids)==49 and set(r)=={(i,a) for i in ids for a in arms}
paired={}
for arm in arms[1:]:
    j=sum(r[i,'original'] and not r[i,arm] for i in ids)
    k=sum(r[i,arm] and not r[i,'original'] for i in ids)
    paired[arm]={'original_only':j,'control_only':k,'p_one_sided_exact':sum(math.comb(j+k,t) for t in range(j,j+k+1))/2**(j+k)}
out=dict(model='Qwen/Qwen2.5-0.5B',revision='060db6499f32faf8b98477b0a26969ef7d8b9987',weight_sha256=q['model_sha256'],panel_sha256=q['panel_sha256'],n=len(ids),exact={a:sum(r[i,a] for i in ids) for a in arms},paired=paired,test_accessed=False)
(here/'QWEN-SUMMARY.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
