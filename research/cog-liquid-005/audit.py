import hashlib,json,math,statistics
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
corpus={k:sha(root/'corpus'/v) for k,v in [('train','train.bin'),('valid','valid.bin'),('tokenizer','tokenizer.json'),('manifest','manifest.json')]}
src={k:sha(root/'reference'/v) for k,v in [('model.py','reference.py'),('train.py','train.py')]}
rows=[]; curves={}; failures=[]
for d in sorted((root/'runs').glob('nano-*')):
 try:
  receipt=json.loads((d/'receipt.json').read_text());ident=json.loads((d/'identity.json').read_text());a,seed=d.name[5:].rsplit('-',1); seed=int(seed)
  assert ident==receipt['identity']; assert ident['config']['arm']==a and ident['seed']==seed; assert ident['hashes']==corpus;assert ident['source']==src; assert receipt['completed_steps']==4150 and receipt['target_tokens']==33996800
  assert abs(ident['params']-1700000)/1700000<.001
  assert ident['seq']==256 and ident['batch']==8 and ident['accum']==4 and ident['eval_batches']==128 and ident['lr']==.0003 and ident['clip']==1.0 and ident['warmup']==.02 and ident['tokens']==33996800 and ident['bf16']==False and ident['torch_version']=='2.10.0+cpu'
  assert sha(d/'checkpoint.pt')==receipt['checkpoint_sha256'] and sha(d/'metrics.jsonl')==receipt['metrics_sha256']
  records=[json.loads(s) for s in (d/'metrics.jsonl').read_text().splitlines()];assert len(records)==4150
  assert all(r['step']==i+1 and r['target_tokens']==8192*(i+1) and all(math.isfinite(r[k]) for k in ('train_nll','grad_norm','lr','train_seconds')) for i,r in enumerate(records))
  evals=[r for r in records if 'valid_nll' in r];assert [r['step'] for r in evals]==list(range(400,4001,400))+[4150];assert all(math.isfinite(r['valid_nll']) for r in evals)
  nll=records[-1]['valid_nll'];tm=sum(r['train_seconds'] for r in records)
  rows.append(dict(arm=a,seed=seed,params=ident['params'],tokens=receipt['target_tokens'],nll=nll,ppl=math.exp(nll),train_seconds=tm,tokens_per_sec=receipt['target_tokens']/tm,grad_norm_max=max(r['grad_norm'] for r in records),checkpoint_sha256=receipt['checkpoint_sha256'],metrics_sha256=receipt['metrics_sha256']))
  curves[d.name]=[dict(step=r['step'],target_tokens=r['target_tokens'],nll=r['valid_nll']) for r in evals]
 except Exception as e:failures.append({'run':d.name,'error':repr(e)})
by=defaultdict(list)
for r in rows:by[r['arm']].append(r)
groups={a:dict(seeds=[r['seed'] for r in rs],mean_nll=statistics.mean(r['nll'] for r in rs),sd_nll=statistics.stdev(r['nll'] for r in rs) if len(rs)>1 else None,ppl_from_mean_nll=math.exp(statistics.mean(r['nll'] for r in rs)),mean_train_seconds=statistics.mean(r['train_seconds'] for r in rs),mean_tokens_per_sec=statistics.mean(r['tokens_per_sec'] for r in rs)) for a,rs in by.items()}
paired={}; liquid={r['seed']:r['nll'] for r in by['liquid']}
for a,rs in by.items():
 if a=='liquid':continue
 ds=[r['nll']-liquid[r['seed']] for r in rs if r['seed'] in liquid]; m=statistics.mean(ds);sd=statistics.stdev(ds) if len(ds)>1 else None
 paired[a]=dict(deltas=ds,mean_delta=m,relative_perplexity_reduction=1-math.exp(-m),ci95=[m-4.302653*sd/math.sqrt(3),m+4.302653*sd/math.sqrt(3)] if len(ds)==3 else None)
report=dict(rows=rows,groups=groups,paired_control_minus_liquid=paired,corpus_hashes=corpus,source_hashes=src,curves=curves,failures=failures,expected=21,verified=len(rows),target_tokens=sum(r['tokens'] for r in rows))
(root/'audit.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps({k:report[k] for k in ('groups','paired_control_minus_liquid','failures','verified','target_tokens')},indent=2));assert not failures
