import json,itertools,glob,hashlib,sys
from pathlib import Path
import numpy as np,torch
from safetensors.torch import load_file
from run008 import P,OLD,ARMS,SEEDS,MODES,Score,mask,cache,evalpred,load_parent,SHA

def audit():
 torch.set_num_threads(1)
 records={};n=0;replays=0;fits=0
 for arm,seed in itertools.product(ARMS,SEEDS):
  d=P/'runs'/f'{arm}-{seed}';r=json.loads((d/'result.json').read_text());assert SHA(d/'predictions.npz')==r['raw_sha'];mods={};model=load_parent(arm,seed)
  for mode in MODES:
   f=d/f'{mode}.safetensors';assert SHA(f)==r['train'][mode]['sha'];m=Score();m.load_state_dict(load_file(str(f)),strict=True);m.eval();mods[mode]=m;fits+=1
  with np.load(d/'predictions.npz') as pr,torch.no_grad():
   for path in sorted((P/'tapes').glob('*.npz')):
    if path.name.startswith('train'):continue
    panel=path.stem;met=r['panels'][panel];used=set()
    with np.load(path) as z:
     y,cy,rev,stale=(z[k] for k in ('y','cy','rev','stale'));out=[];sel=[];ad=[]
     for j,k in enumerate(('x','cx')):
      f,l,aff=cache(model,z[k],z['q']);o,s,a=evalpred(l,f,aff,mods);out.append(o);sel.append(s);ad.append(a);key=panel+'__candidate'+str(j);assert np.array_equal(pr[key],l.argmax(-1).numpy());used.add(key)
     for k in out[0]:
      key=panel+'__'+k;p=pr[key];used.add(key);assert np.array_equal(p,torch.stack([out[0][k],out[1][k]],1).numpy());ok=p[:,0]==y;cf=p[:,1]==cy;row={'pairs':int(ok.all(-1).sum()),'cf_pairs':int(cf.all(-1).sum()),'both_pairs':int((ok.all(-1)&cf.all(-1)).sum()),'answers':int(ok.sum()),'stale_errors':int(((p[:,0,0]==stale)&rev).sum()),'revision_n':int(rev.sum())};assert row==met[k],(arm,seed,panel,k,row,met[k]);n+=p.size
     cand0=pr[panel+'__candidate0'];cand1=pr[panel+'__candidate1'];hit=(cand0==y[...,None]).any(-1).all(-1);hit1=(cand1==cy[...,None]).any(-1).all(-1);assert met['oracle']=={'pairs':int(hit.sum()),'both_pairs':int((hit&hit1).sum())}
     for k,(p,c) in sel[0].items():
      key=panel+'__'+k+'_select';raw=pr[key];used.add(key);assert np.array_equal(raw,torch.stack([p,c],-1).numpy());keep=raw[...,1]>=.95;row={'accepted':int(keep.sum()),'wrong':int((keep&(raw[...,0]!=y)).sum()),'total':y.size};assert row==met[k+'_select'];n+=raw.size
     for k,(p,c,e) in ad[0].items():
      key=panel+'__'+k+'_adaptive';raw=pr[key];used.add(key);assert np.array_equal(raw,torch.stack([p,c,e.long()],-1).numpy());row={'pairs':int((raw[...,0]==y).all(-1).sum()),'reads':int(raw[...,1].sum()),'total':y.size,'early':int(raw[...,2].sum()),'wrong_early':int(((raw[...,2]>0)&(raw[...,0]!=y)).sum())};assert row==met[k+'_adaptive'];n+=raw.size
     assert used=={k for k in pr.files if k.startswith(panel+'__')};replays+=sum(pr[k].size for k in used)
  records[arm+'-'+str(seed)]=r;print('replayed',arm,seed,flush=True)
 rng=np.random.default_rng(880042);summary={};intervals={}
 for arm in ARMS:
  rr=[records[arm+'-'+str(s)] for s in SEEDS];summary[arm]={};intervals[arm]={}
  for panel in rr[0]['panels']:
   summary[arm][panel]={k:{i:sum(r['panels'][panel][k][i] for r in rr) for i in v} for k,v in rr[0]['panels'][panel].items()}
   z=np.load(P/'tapes'/f'{panel}.npz');y=z['y'];intervals[arm][panel]={}
   for ctrl in ('fixed_all','confidence_all','read_all','ce_all'):
    arr=[]
    for seed in SEEDS:
     with np.load(P/'runs'/f'{arm}-{seed}'/'predictions.npz') as p:
      a=(p[panel+'__full_all'][:,0]==y).all(-1).astype(float);b=(p[panel+'__'+ctrl][:,0]==y).all(-1).astype(float);arr.append(a-b)
    a=np.mean(arr,axis=0);bs=a[rng.integers(len(a),size=(10000,len(a)))].mean(-1)*100;intervals[arm][panel][ctrl]={'diff_pp':float(a.mean()*100),'ci95_pp':np.quantile(bs,[.025,.975]).tolist()}
 (P/'SUMMARY.json').write_text(json.dumps(summary,indent=2));(P/'INTERVALS.json').write_text(json.dumps(intervals,indent=2));(P/'AUDIT.json').write_text(json.dumps({'trained_fits':fits,'archived_original_replay':sum(x['replayed'] for x in records.values()),'new_replayed_values':replays,'recounted_prediction_and_diagnostic_values':n,'parent_weights_verified':len(records),'note':'same-experimenter fresh model reload plus NumPy recount, not external replication'},indent=2));print((P/'AUDIT.json').read_text());print('primary CIs', {a:intervals[a]['held-s0-8'] for a in ARMS})
if __name__=='__main__':audit()
