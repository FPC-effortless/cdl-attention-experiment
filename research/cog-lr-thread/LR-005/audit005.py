import json,numpy as np,time
from pathlib import Path
ROOT=Path(__file__).parent;A=[(0,1),(1,0),(1,1),(1,-1)];R=((np.arange(256)[:,None]>>np.arange(8))&1).astype(np.uint8)
def ix(x,a):
 h,w=x.shape[-2:];i,j=np.indices((h,w));u,v=A[a];return 4*x[..., (i-u)%h,(j-v)%w]+2*x+x[...,(i+u)%h,(j+v)%w]
def run(h,x,d):
 result=np.empty((len(h),*x.shape),np.uint8)
 for a in range(4):
  z=np.flatnonzero(h//256==a)
  if not len(z):continue
  q=np.broadcast_to(x,(len(z),*x.shape));r=R[h[z]%256];rows=np.arange(len(z))[:,None,None]
  for _ in range(d):q=r[rows,ix(q,a)]
  result[z]=q
 return result
def consistent(x,y,h):return h[(run(h,x,1)==y).all((1,2))]
def answer(h,x,d):
 z=run(h,x,d);s=[a.tobytes() for a in z];cnt={}
 for a in s:cnt[a]=cnt.get(a,0)+1
 k=max(cnt.values());j=next(i for i,a in enumerate(s) if cnt[a]==k);return h[j],z[j],len(cnt)
def candidate_table(t):
 return np.array([i for i in range(1024) if all(int(v)==2 or int(v)==int(R[i%256,j]) for j,v in enumerate(t[i//256]))],dtype=np.int64)
# Independent enumeration of demonstrations, selected outputs and certificate claims.
start=time.monotonic();e=np.load(ROOT/'episodes.npz');r=json.loads((ROOT/'results.json').read_text());allh=np.arange(1024);counts={'raw_initial':0,'postprobe':0,'continuous_replays':0,'operator_targets':0};replay=np.load(ROOT/'continuous_predictions.npz')['pred'];diff=[]
for i,row in enumerate(r):
 a,rule,d,s,p,_=e['hidden'][i];a,rule,d,s=map(int,[a,rule,d,s]);x,y=e['x'][i],e['y'][i];q=e['q'][i,:s,:s];target=e['target'][i,:s,:s];true=np.array([a*256+rule]);assert np.array_equal(run(true,q,d)[0],target);counts['operator_targets']+=1
 h=consistent(x,y,allh);assert len(h)==row['initial_hypotheses'];counts['raw_initial']+=1
 for pol,rec in row['methods']['symbolic']['policies'].items():
  pidx=rec['probe'];hh=h if pidx<0 else consistent(e['probes'][i,pidx],run(true,e['probes'][i,pidx],1)[0],h);pr,z,classes=answer(hh,q,d);assert pr==rec['predicted_hypothesis'] and len(hh)==rec['n_hyp'] and classes==rec['answer_classes'] and bool(np.array_equal(z,target))==rec['exact'];counts['postprobe']+=1
  for k in ['HH','U']:assert row['methods'][k]['policies'][pol]==rec
  if pol=='targeted':assert (replay[:,i,:s,:s]==z).all();counts['continuous_replays']+=len(replay)
 diff.append(int(row['methods']['symbolic']['policies']['entropy']['exact'])-int(row['methods']['symbolic']['policies']['random']['exact']))
rng=np.random.default_rng(65121);delta=np.array(diff);draw=delta[rng.integers(len(delta),size=(4000,len(delta)))].mean(1);counts['entropy_vs_random_paired']={'net_gain':int(delta.sum()),'entropy_only':int((delta==1).sum()),'random_only':int((delta==-1).sum()),'bootstrap_95_pct_points':(100*np.quantile(draw,[.025,.975])).tolist()}
# independently check raw acquisition labels and all saved predictions
acq=np.load(ROOT/'acq_test.npz');train=set(acq['train_rules']);test=set(acq['test_rules']);assert len(train)==192 and len(test)==64 and not train&test;counts['acq_test_labels']=0;counts['acq_saved_tables']=0
for size in [4,8,12]:
 x=acq[f'{size}_observations'];labels=acq[f'{size}_labels'];assert set(acq[f'{size}_rules'])<=test
 for row,lab in zip(x,labels):
  d=[set() for _ in range(8)]
  for l,c,r,v in row.astype(int):d[4*l+2*c+r].add(v)
  expected=[2 if not s else 3 if len(s)>1 else next(iter(s)) for s in d];assert list(lab)==expected;counts['acq_test_labels']+=1
 for rr in json.loads((ROOT/'acq_summary.json').read_text()):
  for mode in ['soft','hard'] if 'assoc' in rr['arch'] else ['default']:
   key=f'{size}_{mode}';p=np.load(ROOT/f"acq_{rr['arch']}_{rr['seed']}_pred.npz")[key];assert int((p==labels).all(1).sum())==rr['test'][key]['table_correct'];counts['acq_saved_tables']+=len(p)
counts['seconds']=time.monotonic()-start;(ROOT/'audit.json').write_text(json.dumps(counts,indent=2));print(counts,flush=True)
