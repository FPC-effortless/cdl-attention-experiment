"""Diagnostic breakdown on primary top-five COG predictions, by released relation."""
import csv,argparse,collections as C,json
from pathlib import Path
from run import digest
p=argparse.ArgumentParser();p.add_argument('questions',type=Path);a=p.parse_args()
types=C.defaultdict(set)
for r in csv.DictReader(a.questions.open()): types[digest(r['Question'])].add(r['Question type'])
rows=[list(map(json.loads,Path(f'evidence/pred-liquid-{s}-max_margin.jsonl').read_text().splitlines())) for s in (17,29,43)]
g=C.defaultdict(list)
for i,x in enumerate(rows[0]):
 if x['kind']=='changed' and x['before'] is not None:
    typ='|'.join(sorted(types[x['q']]))
    g[typ].append((i,x['before']))
print(json.dumps({k:dict(n=len(z),
                    both_literals=sum(rows[0][i]['literal'] and rows[0][j]['literal'] for i,j in z),
                    both_annotated_articles=sum(rows[0][i]['rank5'] and rows[0][j]['rank5'] for i,j in z),
                    changed_correct=[sum(x[i]['em'] for i,j in z) for x in rows],
                    pair_correct=[sum(x[i]['em'] and x[j]['em'] for i,j in z) for x in rows])
          for k,z in sorted(g.items())},indent=2))
