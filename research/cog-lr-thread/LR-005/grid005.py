import numpy as np, torch,json,time
from pathlib import Path
from model import NativeLM
ROOT=Path(__file__).parent;PRE=ROOT.parent/'cog_lr_002';AXES=[(0,1),(1,0),(1,1),(1,-1)];RULES=((np.arange(256)[:,None]>>np.arange(8))&1).astype('uint8');HYP=np.repeat(np.arange(4),256);TABLE=np.tile(RULES,(4,1));DEPTHS=[1,2,4,8];POLICIES=['none','random','entropy','targeted']
def patches(x,a):
 u,v=AXES[a];return 4*np.roll(x,(u,v),(-2,-1))+2*x+np.roll(x,(-u,-v),(-2,-1))
def evolve(x,a,r,d):
 for _ in range(d):x=r[patches(x,a)]
 return x
def partial(x,y):
 m=np.full((4,8),2,np.uint8)
 for a in range(4):
  k=patches(x,a)
  for v in (0,1):
   ix=np.unique(k[y==v]);m[a,ix]=np.where((m[a,ix]==2)|(m[a,ix]==v),v,3)
 return m
def combine(m,n):return np.where(n==2,m,np.where((m==2)|(m==n),n,3)).astype('uint8')
def candidates(m):return np.flatnonzero(((m[HYP]==2)|(m[HYP]==TABLE)).all(-1))
def output(h,x,d):
 z=np.broadcast_to(x,(len(h),)+x.shape).copy()
 for a in range(4):
  ix=np.flatnonzero(HYP[h]==a)
  if not len(ix):continue
  y=z[ix];r=TABLE[h[ix]];rows=np.arange(len(ix))[:,None,None]
  for _ in range(d):y=r[rows,patches(y,a)]
  z[ix]=y
 return z
def groups(z):return np.unique(np.packbits(z.reshape(len(z),-1),axis=1),axis=0,return_inverse=True,return_counts=True)[1:]
def modal(h,z):
 g,c=groups(z);i=np.flatnonzero(c[g]==c.max())[0];return int(h[i]),z[i],len(c),int(c.max())
def choose(h,answers,probes):
 g,c=groups(answers);ent=[];utility=[]
 for p in probes:
  b,bc=groups(output(h,p,1));joint=np.zeros((len(bc),len(c)),np.int32);np.add.at(joint,(b,g),1);q=bc/len(h);ent.append(float(-np.sum(q*np.log2(q))));utility.append(float(joint.max(1).sum()/len(h)))
 return int(np.argmax(ent)),int(np.argmax(utility))
def episodes():
 rng=np.random.default_rng(50529);out=[]
 for d in DEPTHS:
  for j in range(512):
   a=int(rng.integers(4));r=int(rng.integers(256));p=float(rng.choice([.1,.25,.5]));s=int(rng.choice([6,8,12]));x=(rng.random((4,4))<p).astype('uint8');y=evolve(x,a,RULES[r],1);q=(rng.random((s,s))<.5).astype('uint8');t=evolve(q,a,RULES[r],d);probes=(rng.random((8,4,4))<.5).astype('uint8');out.append(dict(a=a,r=r,p=p,d=d,s=s,x=x,y=y,q=q,t=t,probes=probes,random=int(rng.integers(8))))
 return out
class Memory:
 def __init__(self,k):
  self.net=NativeLM(k);self.net.load_state_dict(torch.load(PRE/f'{k}_aux.pt',weights_only=True));self.net.eval();self.memo={};self.seconds=0
 @torch.no_grad()
 def ingest(self,tables):
  todo=sorted(set(tuple(t) for t in np.asarray(tables).reshape(-1,8))-self.memo.keys());start=time.monotonic()
  for i in range(0,len(todo),128):
   ts=todo[i:i+128];xs=[]
   for t in ts:
    x=[94]
    for j in range(8):x.extend([65+j,62,65+int(t[j]),59])
    x.extend([63,65,49,61]);xs.append(x)
   _,st=self.net(torch.tensor(xs),carry=True);s=st[0][0][1][:,:8];dec=self.net.payload_probe[0](s).argmax(-1)
   for t,slot,y in zip(ts,s,dec):self.memo[t]=(slot.clone(),y.numpy().astype('uint8'))
  self.seconds+=time.monotonic()-start
 def decode(self,m):return np.array([self.memo[tuple(t)][1] for t in m])
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);e=episodes();mats=[partial(z['x'],z['y']) for z in e];mems={k:Memory(k) for k in ['HH','U']}
 for k,m in mems.items():m.ingest(mats);print(k,'initial tables',len(m.memo),m.seconds,flush=True)
 records=[];selected=[];extra=[];t0=time.monotonic();initmatch={k:0 for k in mems}
 for i,(ep,m) in enumerate(zip(e,mats)):
  h=candidates(m);truth=256*ep['a']+ep['r'];assert truth in h;ref=np.flatnonzero((output(np.arange(1024),ep['x'],1)==ep['y']).all((1,2)));assert np.array_equal(h,ref)
  rec={'id':i,'depth':ep['d'],'size':ep['s'],'density':ep['p'],'truth':truth,'initial_hypotheses':len(h),'m':m.tolist(),'methods':{}};choices={}
  for k in ['symbolic','HH','U']:
   dm=m if k=='symbolic' else mems[k].decode(m);hh=candidates(dm);match=np.array_equal(h,hh)
   if k!='symbolic':initmatch[k]+=int(match)
   if not len(hh):rec['methods'][k]={'empty':True};continue
   key=tuple(hh)
   if key not in choices:
    ans=output(hh,ep['q'],ep['d']);_,_,nclass,_=modal(hh,ans);en,ta=choose(hh,ans,ep['probes']) if nclass>1 else (0,0);choices[key]=(nclass,en,ta)
   nclass,en,ta=choices[key];rec['methods'][k]={'initial_candidate_set_match':bool(match),'initial_table_exact':bool(np.array_equal(m,dm)),'policies':{}}
   for policy,pidx in zip(POLICIES,[-1,ep['random'],en,ta]):
    used=pidx>=0 and nclass>1
    if used:
     probe=ep['probes'][pidx];observed=evolve(probe,ep['a'],RULES[ep['r']],1);nm=combine(m,partial(probe,observed));extra.append(nm)
    else:nm=m
    selected.append((i,k,policy,nm,int(pidx if used else -1)))
  records.append(rec)
  if (i+1)%512==0:print('episodes',i+1,time.monotonic()-t0,flush=True)
 for k,m in mems.items():m.ingest(extra);print(k,'all tables',len(m.memo),m.seconds,flush=True)
 cached={};last_i=-1
 for i,k,policy,nm,probe in selected:
  if i!=last_i:cached={};last_i=i
  ep=e[i];dm=nm if k=='symbolic' else mems[k].decode(nm);h=candidates(dm);p=records[i]['methods'][k]['policies'];ref=candidates(nm);truth=256*ep['a']+ep['r'];item={'probe':probe,'n_hyp':len(h),'set_match':bool(np.array_equal(h,ref)),'table_exact':bool(np.array_equal(dm,nm)),'truth_retained':bool(truth in h)}
  if len(h):
   key=tuple(h)
   if key not in cached:cached[key]=modal(h,output(h,ep['q'],ep['d']))
   pr,z,classes,mass=cached[key];item.update(predicted_hypothesis=pr,answer_classes=classes,modal_mass=mass/len(h),exact=bool(np.array_equal(z,ep['t'])),cells=int((z==ep['t']).sum()),total=int(z.size),certified=classes==1);assert not(item['certified'] and item['truth_retained'] and not item['exact'])
  else:item.update(predicted_hypothesis=-1,answer_classes=0,modal_mass=0.,exact=False,cells=0,total=ep['s']**2,certified=False)
  p[policy]=item
 np.savez_compressed(ROOT/'episodes.npz',x=np.stack([z['x'] for z in e]),y=np.stack([z['y'] for z in e]),q=np.array([np.pad(z['q'],((0,12-z['s']),(0,12-z['s']))) for z in e]),target=np.array([np.pad(z['t'],((0,12-z['s']),(0,12-z['s']))) for z in e]),probes=np.stack([z['probes'] for z in e]),hidden=np.array([[z['a'],z['r'],z['d'],z['s'],z['p'],z['random']] for z in e]))
 (ROOT/'results.json').write_text(json.dumps(records));summary={'oracle_initial_set_matches':len(e),'initial_set_matches':initmatch,'memory':{},'methods':{}}
 for k,m in mems.items():
  summary['memory'][k]={'unique_partial_tables':len(m.memo),'ingestion_seconds':m.seconds,'exact_unique':int(sum(np.array_equal(t,y) for t,(s,y) in m.memo.items()))};m.ingest(RULES);torch.save({'rules':torch.tensor(RULES),'slots':torch.stack([m.memo[tuple(t)][0] for t in RULES])},ROOT/f'{k}_rule_slots.pt')
 for k in ['symbolic','HH','U']:
  summary['methods'][k]={}
  for p in POLICIES:
   rows=[r['methods'][k].get('policies',{}).get(p,dict(exact=False,cells=0,total=r['size']**2,certified=False,probe=-1,n_hyp=0,set_match=False,table_exact=False,truth_retained=False)) for r in records]
   def summ(rr):return {**{x:sum(r[x] for r in rr) for x in ['exact','certified','cells','total','set_match','table_exact','truth_retained']},'n':len(rr),'probes':sum(r['probe']>=0 for r in rr),'mean_candidates':float(np.mean([r['n_hyp'] for r in rr]))}
   summary['methods'][k][p]={'all':summ(rows),'depth':{str(d):summ([r for r,ep in zip(rows,e) if ep['d']==d]) for d in DEPTHS},'size':{str(s):summ([r for r,ep in zip(rows,e) if ep['s']==s]) for s in [6,8,12]}}
 (ROOT/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary['memory']),flush=True)
 for k,ms in summary['methods'].items():print(k,{p:s['all'] for p,s in ms.items()},flush=True)
if __name__=='__main__':main()
