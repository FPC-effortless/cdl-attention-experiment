"""Cross-check row alignment, exact accuracy, and the committed head digests."""
import json,hashlib
from pathlib import Path
p=Path('evidence');m=json.loads((p/'RESULTS.json').read_text()); assert m['clark_instances']==1518
for k,b in m['arms'].items():
    pred=[json.loads(x) for x in (p/f'pred-{k}.jsonl').read_text().splitlines()]
    f=p/('head-'+'-'.join(k.split('-')[:2])+'.pt')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==b['head']
    assert len(pred)==m['clark_instances']
    for mode in ('all','first','changed','stable'):
        ii=[i for i,a in enumerate(pred) if mode=='all' or a['kind']==mode]
        z=b['metrics'][mode]
        assert z['n']==len(ii) and z['em']==sum(pred[i]['em'] for i in ii)
        jj=[i for i in ii if pred[i]['before'] is not None]; assert len(jj)==z['paired_n']
        assert z['both']==sum(pred[i]['em'] and pred[pred[i]['before']]['em'] for i in jj)
        assert all(pred[i]['before']<i and pred[i]['q']==pred[pred[i]['before']]['q'] and pred[i]['cut']>pred[pred[i]['before']]['cut'] for i in jj)
print('Verified',len(m['arms']),'scored readout conditions and head digests')
