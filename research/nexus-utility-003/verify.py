import json, pathlib, collections, sys
out=pathlib.Path(sys.argv[1]); summary=json.loads((out/'summary.json').read_text())
lock=json.loads((out/'dev_lock.json').read_text())
assert summary['metadata']==lock
counts={k:collections.Counter() for k in lock['thresholds']}
ids=set()
for l in (out/'test_scores.jsonl').open():
 r=json.loads(l)
 assert r['id'] not in ids
 ids.add(r['id'])
 for k,(t,_) in lock['thresholds'].items():
  hit=r['scores'][k]>=t
  counts[k][('tp' if hit else 'fn') if r['factual'] else ('fp' if hit else 'tn')]+=1
assert len(ids)==lock['splits']['test']['rows']
for k, d in counts.items():
 assert all(d[c]==summary['metrics'][k]['test'][c] for c in ('tp','fn','tn','fp'))
print(f'Rescored {len(ids)} unique test edits and matched {len(counts)*4} confusion counts.')
