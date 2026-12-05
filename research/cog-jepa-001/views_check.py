"""Counts identical readout inputs for every arm without fitting or scoring."""
import argparse,collections as C,json,hashlib
from pathlib import Path
from tokenizers import Tokenizer
import run
p=argparse.ArgumentParser();p.add_argument('tokenizer',type=Path);p.add_argument('squad',type=Path);p.add_argument('clark',type=Path);p.add_argument('--out',type=Path,default=Path('preflight/QA_INPUTS.json'));a=p.parse_args()
tk=Tokenizer.from_file(str(a.tokenizer))
tr,dv=run.sq(tk,a.squad)
rows,meta=run.clark(tk,a.clark)
hash_input=hashlib.sha256()
for v in meta:
 i=v['indices'][0]
 hash_input.update(json.dumps((v['q'],v['cut'],rows[i][0] if i is not None else None),separators=(',',':')).encode())
d=dict(train_windows=len(tr),validation_windows=len(dv),real_clark_snapshots=len(meta),slices=C.Counter(x['kind'] for x in meta),pairs=sum(x['kind']=='changed' and x['before'] is not None for x in meta),has_gold_question_side_inputs=False,packed_questions_sha256=hash_input.hexdigest(),training_steps=0,checkpoint_predictions=0)
a.out.write_text(json.dumps(d,indent=2)+'\n'); print(d)
