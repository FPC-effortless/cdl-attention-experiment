"""Never count incomplete runs as completed; paired results only on verified receipts."""
import hashlib,json,math,statistics
from pathlib import Path
arms=['liquid','free','lfm','native','unified','gqa','gru']; seeds=[17,29,43]; rows=[]; identities=[]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
for arm in arms:
 for seed in seeds:
  d=Path('artifacts')/f'nano-{arm}-{seed}'; row={'arm':arm,'seed':seed,'status':'missing_or_incomplete'}
  try:
   receipt=json.loads((d/'receipt.json').read_text()); ident=receipt['identity']; assert receipt['target_tokens']==33996800 and receipt['completed_steps']==4150;assert ident['config']['arm']==arm and ident['seed']==seed;assert sha(d/'metrics.jsonl')==receipt['metrics_sha256'] and sha(d/'checkpoint.pt')==receipt['checkpoint_sha256']; records=[json.loads(s) for s in (d/'metrics.jsonl').read_text().splitlines()]; assert len(records)==4150 and records[-1]['step']==4150 and all(r['step']==i+1 and r['target_tokens']==8192*(i+1) for i,r in enumerate(records)); loss=records[-1]['valid_nll'];assert math.isfinite(loss);identities.append(ident['hashes']);row.update(status='complete',nll=loss,ppl=math.exp(loss),train_seconds=sum(r['train_seconds'] for r in records),params=ident['params'])
  except (OSError,KeyError,ValueError,AssertionError,OverflowError) as e:row['error']=type(e).__name__+': '+str(e)
  rows.append(row)
common=bool(identities) and all(i==identities[0] for i in identities); by={(r['arm'],r['seed']):r for r in rows if r['status']=='complete'};paired={}
if common:
 for arm in arms:
  if all((a,s) in by for a in (arm,'liquid') for s in seeds):
   vals=[by[(arm,s)]['nll']-by[('liquid',s)]['nll'] for s in seeds];paired[arm]={'control_minus_liquid_nll':statistics.mean(vals),'per_seed':vals,'mean_nll':statistics.mean(by[(arm,s)]['nll'] for s in seeds)}
report=dict(expected=21,complete=len(by),same_input_hashes=common,paired=paired,runs=rows,scope='TinyStories narrow synthetic English, not broad language competence')
Path('aggregate.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));assert len(by)==21 and common,'Incomplete or mismatched campaign'
