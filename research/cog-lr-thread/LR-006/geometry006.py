import itertools,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent
OFF=np.array([(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)])
PAIRS=np.array(list(itertools.combinations(range(8),2)))
RULES=((np.arange(256)[:,None]>>np.arange(8))&1).astype(np.uint8)
ESS=np.flatnonzero(np.logical_and.reduce([(RULES!=RULES[:,np.arange(8)^b]).any(1) for b in [1,2,4]]))
rng=np.random.default_rng(60600);split=rng.permutation(ESS);TRAIN_R,TEST_R=split[:len(split)*3//4],split[len(split)*3//4:];sp=rng.permutation(28);TRAIN_G,TEST_G=sp[:20],sp[20:]
BITS=((np.arange(8)[:,None]>>np.array([2,1,0]))&1).astype(np.float32)
def patches(x,g):
 a,b=OFF[PAIRS[g]];return 4*np.roll(x,tuple(a),(-2,-1))+2*x+np.roll(x,tuple(b),(-2,-1))
def evolve(x,g,r,d):
 for _ in range(d):x=RULES[r][patches(x,g)]
 return x
def tables(x,y):
 m=np.empty((28,8),np.uint8)
 for g in range(28):
  k=patches(x,g).ravel();v=y.ravel();c=np.bincount(2*k+v,minlength=16).reshape(8,2)>0;m[g]=np.where(c[:,0],np.where(c[:,1],3,0),np.where(c[:,1],1,2))
 return m
def raw(x,y):
 k=np.stack([patches(x,g).ravel() for g in range(28)]);v=np.broadcast_to(y.ravel(),k.shape);return np.concatenate([BITS[k],v[...,None]],-1).astype(np.float32)
def candidate_rules(m):return np.argwhere(((m[:,None,:]==2)|(m[:,None,:]==RULES[None,:,:])).all(-1))
def output(h,x,d=None):
 z=np.broadcast_to(x,(len(h),)+x.shape).copy()
 for g in np.unique(h[:,0]):
  ix=np.flatnonzero(h[:,0]==g);y=z[ix];r=RULES[h[ix,1]];row=np.arange(len(ix))[:,None,None];dd=np.full(len(ix),d) if d is not None else h[ix,2];out=y.copy()
  for k in range(1,int(dd.max())+1):
   y=r[row,patches(y,int(g))];out[dd==k]=y[dd==k]
  z[ix]=out
 return z
def depth_candidates(gr,x,y):
 if not len(gr):return np.empty((0,3),np.int64)
 z=np.broadcast_to(x,(len(gr),)+x.shape).copy();rows=[]
 for d in range(1,9):
  z2=np.empty_like(z)
  for g in np.unique(gr[:,0]):
   ix=np.flatnonzero(gr[:,0]==g);r=RULES[gr[ix,1]];z2[ix]=r[np.arange(len(ix))[:,None,None],patches(z[ix],int(g))]
  z=z2;ok=(z==y).all((1,2));rows.extend([(*v,d) for v in gr[ok]])
 return np.array(rows,dtype=np.int64).reshape(-1,3)
def groups(z):return np.unique(np.packbits(z.reshape(len(z),-1),axis=1),axis=0,return_inverse=True,return_counts=True)[1:]
def score(h,q,target,truth):
 if not len(h):return dict(n=0,correct=False,unique=False,retained=False,geometry_n=0,depth_n=0,selected=[-1,-1,-1],modal_mass=0.)
 h=h[np.lexsort((h[:,2],h[:,1],h[:,0]))];z=output(h,q);g,c=groups(z);i=np.flatnonzero(c[g]==c.max())[0];return dict(n=len(h),correct=bool((z[i]==target).all()),unique=len(c)==1,retained=bool((h==truth).all(1).any()),geometry_n=len(np.unique(h[:,0])),depth_n=len(np.unique(h[:,2])),selected=h[i].tolist(),modal_mass=float(c.max()/len(h)))
def episodes():
 rng=np.random.default_rng(60601)
 for d in range(1,9):
  for i in range(256):
   g=int(rng.choice(TEST_G));r=int(rng.choice(TEST_R));s=int(rng.choice([6,8,12]));dens=rng.choice([.1,.25,.5],size=2);x=(rng.random((2,4,4))<dens[:,None,None]).astype('uint8');y=evolve(x,g,r,1);xd=(rng.random((4,4))<.4).astype('uint8');yd=evolve(xd,g,r,d);q=(rng.random((s,s))<.5).astype('uint8');t=evolve(q,g,r,d);probes=(rng.random((8,4,4))<.5).astype('uint8');yield x,y,xd,yd,q,t,np.array([g,r,d]),probes,int(rng.integers(16))
def probe(h,probes,truth,which):
 opts=[];ents=[]
 for d in [1,None]:
  for x in probes:
   z=output(h,x,d);_,c=groups(z);p=c/len(h);ents.append(float(-np.sum(p*np.log2(p))));opts.append(z)
 idx=int(np.argmax(ents)) if which=='entropy' else which
 g,r,d=truth;y=evolve(probes[idx%8],int(g),int(r),1 if idx<8 else int(d));return h[(opts[idx]==y).all((1,2))],idx

def run():
 t0=time.monotonic();rows=[];saved=[];csets=[]
 for i,(x,y,xd,yd,q,t,truth,probes,random) in enumerate(episodes()):
  m=tables(x,y);gr=candidate_rules(m);h=depth_candidates(gr,xd,yd);assert (h==truth).all(1).any();csets.append(h);base=score(h,q,t,truth);rec={'i':i,'truth':truth.tolist(),'size':len(q),'one_step_candidates':len(gr),'base':base,'geometry_given':score(h[h[:,0]==truth[0]],q,t,truth),'depth_given':score(h[h[:,2]==truth[2]],q,t,truth)}
  for method in ['random','entropy']:
   hh,p=probe(h,probes,truth,random if method=='random' else 'entropy') if not base['unique'] else (h,-1);rec[method]=score(hh,q,t,truth);rec[method]['probe']=p;assert rec[method]['retained']
  rows.append(rec);pad=lambda z:np.pad(z,((0,12-len(z)),(0,12-len(z))))
  saved.append([x,y,xd,yd,pad(q),pad(t),truth,probes,random,m]);
  if (i+1)%256==0:print('exact',i+1,'seconds',round(time.monotonic()-t0,1),flush=True)
 np.savez_compressed(ROOT/'episodes.npz',**{k:np.stack([s[j] for s in saved]) for j,k in enumerate(['x','y','xd','yd','q','target','truth','probes','random','table'])},size=np.array([r['size'] for r in rows]),train_rules=TRAIN_R,test_rules=TEST_R,train_geometry=TRAIN_G,test_geometry=TEST_G,offsets=OFF,pairs=PAIRS)
 np.savez_compressed(ROOT/'candidate_sets.npz',h=np.concatenate(csets),offset=np.r_[0,np.cumsum([len(h) for h in csets])]);(ROOT/'exact_predictions.json').write_text(json.dumps(rows));
 def summ(rows,k):
  v=[r[k] for r in rows];return dict(n=len(v),correct=sum(x['correct'] for x in v),unique=sum(x['unique'] for x in v),retained=sum(x['retained'] for x in v),mean_hypotheses=float(np.mean([x['n'] for x in v])),mean_geometries=float(np.mean([x['geometry_n'] for x in v])),mean_depths=float(np.mean([x['depth_n'] for x in v])),probes=sum(x.get('probe',-1)>=0 for x in v))
 out={k:{'all':summ(rows,k),'depth':{str(d):summ([r for r in rows if r['truth'][2]==d],k) for d in range(1,9)}} for k in ['base','geometry_given','depth_given','random','entropy']};out['seconds']=time.monotonic()-t0;(ROOT/'exact_summary.json').write_text(json.dumps(out,indent=2));print({k:v['all'] for k,v in out.items() if isinstance(v,dict)},flush=True)
if __name__=='__main__':run()
