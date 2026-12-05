"""Produce replay-only tensor copies and provenance receipts from original checkpoints."""
import argparse,hashlib,json
from pathlib import Path
import torch
from intake import sha
p=argparse.ArgumentParser();p.add_argument("src",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
out=a.out
(out/'nano-shared-corpus').mkdir(parents=True,exist_ok=True)
tp=a.src/'nano-shared-corpus/tokenizer.json'
(out/'nano-shared-corpus/tokenizer.json').write_bytes(tp.read_bytes())
for s in (17,29,43):
 for arm in ('liquid','gru'):
  n=f'nano-{arm}-{s}'; source=a.src/n; d=out/n;d.mkdir(exist_ok=True)
  rc=json.loads((source/'receipt.json').read_text()); ck=source/'checkpoint.pt'
  assert sha(ck)==rc['checkpoint_sha256']; assert sha(tp)==rc['identity']['hashes']['tokenizer']
  data=torch.load(ck,weights_only=True,map_location='cpu'); assert data['identity']==rc['identity']
  torch.save({x:data[x] for x in ('identity','model')},d/'checkpoint.pt')
  for k,v in torch.load(d/'checkpoint.pt',weights_only=True,map_location='cpu')['model'].items():
   assert torch.equal(v,data['model'][k])
  (d/'receipt.json').write_text(json.dumps(rc|dict(checkpoint_sha256=sha(d/'checkpoint.pt'),original_checkpoint_sha256=rc['checkpoint_sha256']),indent=2)+'\n')
