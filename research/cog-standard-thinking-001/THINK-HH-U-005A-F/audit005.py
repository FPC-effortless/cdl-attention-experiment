import re, pathlib, json, hashlib, time, collections, sys, itertools
import numpy as np, torch
from safetensors.torch import load_file
import run as a
import extend as b
import refine as c
P=a.P; SHA=a.SHA
record=re.compile(r'([a-h]{2})([A-H]);|([a-h]{2})=([A-H])!|([a-h]{2})/([A-H])\.')
query=re.compile(r'(?:\?|#|\[)([a-h]{2})(?:[:=\]])')
def parse(raw):
 s=bytes(raw).decode().strip(); matches=list(record.finditer(s));assert matches and ''.join(m.group(0) for m in matches)==s,s
 return tuple((m.group(1) or m.group(3) or m.group(5),ord(m.group(2) or m.group(4) or m.group(6))) for m in matches)
def world(records):return tuple(sorted(dict(records).items()))
def labels(records,q):
 qs=[query.fullmatch(bytes(z).decode()).group(1) for z in q];return [dict(records)[k] for k in qs],qs

def dataaudit():
 allprevious=set(); res={}; nlabels=0
 for folder in ('tapes','extend_tapes','refine_tapes'):
  trainordered=set();traintables=set();evalordered=set();evaltables=set();ordered_overlap=0;table_overlap=0;previous_overlap=0;evalduplicate=0;ctr=collections.Counter();
  for f in sorted((P/folder).glob('train*.npz')):
   with np.load(f) as z:
    for x,q,y,rev in zip(z['x'],z['q'],z['y'],z['rev']):
     rec=parse(x);target,qs=labels(rec,q);assert np.array_equal(y,target);assert bool(len(rec)>len(dict(rec)))==bool(rev);assert len(set(qs))==2 and y[0]!=y[1]; assert all((ord(k[0])-97+ord(k[1])-97)%4!=0 for k in dict(rec));trainordered.add(rec);traintables.add(world(rec));ctr['train_world_presentations']+=1;nlabels+=2
  for f in sorted((P/folder).glob('*.npz')):
   if f.name.startswith('train'):continue
   with np.load(f) as z:
    for x,q,y,cx,cy,rev in zip(z['x'],z['q'],z['y'],z['cx'],z['cy'],z['rev']):
     rec=parse(x);cf=parse(cx);target,qs=labels(rec,q);ct,cqs=labels(cf,q);assert np.array_equal(y,target) and np.array_equal(cy,ct);assert qs==cqs and len(set(qs))==2 and y[0]!=y[1];assert bool(len(rec)>len(dict(rec)))==bool(rev);assert len(rec)==len(cf);ix=[i for i,(r,s) in enumerate(zip(rec,cf)) if r!=s];assert len(ix)==1 and rec[ix[0]][0]==cf[ix[0]][0]==qs[0] and ix[0]==max(i for i,v in enumerate(rec) if v[0]==qs[0]);assert cy[0]!=y[0] and cy[1]==y[1];assert all(((ord(k[0])-97+ord(k[1])-97)%4==0)==f.name.startswith('held') for k in dict(rec));
     for r in (rec,cf):
      w=world(r);ordered_overlap+=int(r in trainordered);table_overlap+=int(w in traintables);previous_overlap+=int(w in allprevious);evalduplicate+=int(w in evaltables);evalordered.add(r);evaltables.add(w)
     ctr['eval_world_pairs']+=1;nlabels+=4
  res[folder]={**ctr,'unique_train_final_tables':len(traintables),'ordered_eval_train_overlap':ordered_overlap,'final_table_eval_train_overlap':table_overlap,'previous_phase_table_overlap':previous_overlap,'within_phase_eval_table_duplicate':evalduplicate}
  assert ordered_overlap==0
  if folder!='tapes':print('SPLIT_CHECK',folder,res[folder],flush=True)
  allprevious|=traintables|evaltables
 return res,nlabels

def score(p,y,cy,rev):
 good=p[:,0]==y;pair=good.all(-1);cg=(p[:,1]==cy).all(-1)
 return {'n':len(y),'answers':int(good.sum()),'pairs':int(pair.sum()),'cf_pairs':int(cg.sum()),'both_pairs':int((pair&cg).sum()),'revision_pairs':int((pair&rev).sum()),'n_revision':int(rev.sum()),'shuffle_pairs':int((p[:,2]==y).all(-1).sum()),'erased_pairs':int((p[:,3]==y).all(-1).sum()),'query_swap_pairs':int((p[:,4]==y[:,::-1]).all(-1).sum()),'fixed_pairs':int((p[:,5]==y).all(-1).sum())}
def check_preds(p,metrics,tapes):
 n=0
 with np.load(p) as z:
  assert set(z.files)==set(metrics)
  for k in z.files:
   with np.load(P/tapes/f'{k}.npz') as d:assert score(z[k],d['y'],d['cy'],d['rev'])==metrics[k],(p,k);n+=z[k].size
 return n

def reload(job):
 folder,arm,seed=job;torch.set_num_threads(1);rdir=P/folder/f'{arm}-{seed}';r=json.loads((rdir/'result.json').read_text());assert SHA(rdir/'weights.safetensors')==r['sha'] and SHA(rdir/'resume.pt')==r['resume_sha'];
 if folder=='runs':m=a.make(arm);tapes='tapes';evalarm=arm
 elif folder=='ext_runs':m,parent=b.make(arm,seed);assert parent==r['parent_sha'];tapes='extend_tapes';evalarm=arm
 else:m,parent=c.make(arm,seed);assert parent==r['parent_sha'];tapes='refine_tapes';evalarm='delta64'
 m.load_state_dict(load_file(str(rdir/'weights.safetensors')),strict=True);n=check_preds(rdir/'predictions.npz',r['metrics'],tapes);rep=0;before=0;repbefore=0
 with np.load(rdir/'predictions.npz') as saved:
  for k in saved.files:
   metrics,p=a.evalset(m,a.load(P/tapes/f'{k}.npz'),evalarm);assert np.array_equal(p,saved[k]),(folder,arm,seed,k);rep+=p.size
 if folder=='ext_runs':
  before=check_preds(rdir/'parent_predictions.npz',r['before'],tapes);m0,_=b.make(arm,seed)
  with np.load(rdir/'parent_predictions.npz') as saved:
   for k in saved.files:
    _,p=a.evalset(m0,a.load(P/tapes/f'{k}.npz'),evalarm);assert np.array_equal(p,saved[k]);repbefore+=p.size
 print('audited',folder,arm,seed,n,before,flush=True);return {'folder':folder,'arm':arm,'seed':seed,'scored_prediction_values':n+before,'replayed_prediction_values':rep+repbefore}

@torch.inference_mode()
def parent_and_stream():
 result={};maxgram=maxrhs=maxlogit=0.;parity=0.
 for seed in a.SEEDS:
  parent,_=c.make('delta',seed);r,p=c.evaluate(parent);result[str(seed)]={'metrics':r};np.savez_compressed(P/f'c-parent-{seed}.npz',**p)
  for arm in ('ridge','factor_ridge'):
   m,_=c.make(arm,seed);m.load_state_dict(load_file(str(P/'c_runs'/f'{arm}-{seed}'/'weights.safetensors')));m.eval()
   for k in ('held-s0-2','held-s1-8','held-s0-16','familiar-s0-24'):
    d=a.load(P/'refine_tapes'/f'{k}.npz');x,q=d['x'][:8],d['q'][:8];raw=m.write(m.local(x));key,v,g=raw.split([64,16,1],-1);key=m.key(key,True);v=v.tanh();g=g.sigmoid();rho=(-torch.nn.functional.softplus(m.age_logit)).exp();G=torch.zeros(len(x),64,64);C=torch.zeros(len(x),64,16)
    for t in range(x.size(1)):
     K=key[:,t,:,None];G=rho*G+g[:,t,:,None]*(K@K.transpose(-1,-2));C=rho*C+g[:,t,:,None]*(K@v[:,t,None,:])
    g0,c0=m.acquire(x);lg=m.answer((G,C),q);l0=m.answer((g0,c0),q);maxgram=max(maxgram,float((G-g0).abs().max()));maxrhs=max(maxrhs,float((C-c0).abs().max()));maxlogit=max(maxlogit,float((lg-l0).abs().max()));parity+=int((lg.argmax(-1)==l0.argmax(-1)).sum())
 return result,{'max_gram_error':maxgram,'max_rhs_error':maxrhs,'max_logit_error':maxlogit,'argmax_agreement':parity,'tested_predictions':3*2*4*8*2}

if __name__=='__main__':
 torch.set_num_threads(1)
 from concurrent.futures import ProcessPoolExecutor
 d,n=dataaudit();print('DATA',d,n,flush=True)
 for f in ('PREFIT.json','EXT_PREFIT.json','C_PREFIT.json'):
  lock=json.loads((P/f).read_text());assert all(SHA(P/k)==v for k,v in lock.items());print('PINS',f,len(lock),flush=True)
 jobs=[(folder,r['arm'],r['seed']) for folder in ('runs','ext_runs','c_runs') for path in sorted((P/folder).glob('*/result.json')) for r in [json.loads(path.read_text())]];assert len(jobs)==42
 with ProcessPoolExecutor(4) as e:rows=list(e.map(reload,jobs))
 parent,stream=parent_and_stream();print('STREAM',stream,flush=True);nparent=sum(check_preds(P/f'c-parent-{seed}.npz',parent[str(seed)]['metrics'],'refine_tapes') for seed in a.SEEDS)
 res={'data':d,'data_answer_labels':n,'fits':len(rows),'prediction_values_scored':sum(r['scored_prediction_values'] for r in rows)+nparent,'prediction_values_replayed':sum(r['replayed_prediction_values'] for r in rows),'fresh_parent_prediction_values':nparent,'streaming':stream,'parents':parent,'rows':rows};(P/'AUDIT.json').write_text(json.dumps(res,indent=2));print('COMPLETE',n,len(rows),res['prediction_values_scored'],res['prediction_values_replayed'],flush=True)
