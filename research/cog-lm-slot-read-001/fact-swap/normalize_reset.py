"""Keep old raw reset scores, canonicalize verified identical condition for counts."""
import json,sys
from pathlib import Path
from eval import summary
p=Path(sys.argv[1]); doc=json.loads(p.read_text())
assert list(doc['runs'])==['native','local','history']
for a in doc['runs'].values():
 for r in a['rows']:
  z=r['reset']; s=z['scores']
  assert max(abs(u-v) for u,v in zip(*s))<1e-5
  z['scores']=[s[0],s[0]]
 a['summary']=summary(a['rows'])
Path(sys.argv[2]).write_text(json.dumps(doc,indent=2)+'\n')
