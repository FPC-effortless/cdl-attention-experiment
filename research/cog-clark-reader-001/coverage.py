"""Release-label diagnostic: literal answer in full retrieved articles vs its selected passage."""
import argparse,collections as C,json
from pathlib import Path
from tokenizers import Tokenizer
import run
p=argparse.ArgumentParser();p.add_argument('tokenizer');p.add_argument('data',type=Path);p.add_argument('--wide',action='store_true');a=p.parse_args()
if a.wide:
    # Whole-article read for coverage only. Never used to generate a prediction.
    def whole(tk,q,s):return [(0,0,[],[1],[(0,len(s))])]
    run.bestwindows=whole
_,rr=run.clark(Tokenizer.from_file(a.tokenizer),a.data)
out={}
for lab in ('first','changed','stable'):
    rows=[r for r in rr if r['kind']==lab]
    pp=[r for r in rows if r['before'] is not None]
    out[lab]=dict(observations=len(rows),literal=sum(r['literal'] for r in rows),pairs=len(pp),both_literal=sum(r['literal'] and rr[r['before']]['literal'] for r in pp))
print(json.dumps(out,indent=2))
