import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,json,time
from pathlib import Path
import numpy as np
P=Path(__file__).parent; sys.path.insert(0,str(P.parent/'cog_lr_006'))
from geometry006 import *
N=1024; MENU=16; SAMPLE=8; S=6

def partition(z):
 g,c=groups(z);p=c/len(g);return g,c,float(-np.sum(p*np.log2(p)))
def utility(pg,pc,qg,qc):
 joint=np.zeros((len(pc),len(qc)),np.int64);np.add.at(joint,(pg,qg),1);return joint.max(1).sum()/len(pg)
def sample_ids(n,seed):return np.random.default_rng(seed).choice(n,min(n,SAMPLE),replace=False)
def feat(h,q,probes,seed):
 # only sample candidate predictions used by selector; full candidate set counts available from enumeration
 ids=sample_ids(len(h),seed);sh=h[ids];qg,qc,qe=partition(output(sh,q));qmass=qc.max()/len(sh);hd=np.bincount(h[:,2]-1,minlength=8)/len(h);fs=[]
 for j,x in enumerate(np.concatenate([probes,probes])):
  pg,pc,pe=partition(output(sh,x,1 if j<8 else None));u=utility(pg,pc,qg,qc)
  fs.append([np.log1p(len(h)),len(sh)/8,qmass,qe/3,len(qc)/8,pe/3,len(pc)/8,pc.max()/len(sh),u,u-qmass,j>=8,len(np.unique(h[:,0]))/28,len(np.unique(h[:,1]))/256,*hd])
 return np.asarray(fs,dtype=np.float32)
def statefeat(h,q,seed):
 sh=h[sample_ids(len(h),seed)];_,c,e=partition(output(sh,q));hd=np.bincount(h[:,2]-1,minlength=8)/len(h);return np.asarray([np.log1p(len(h)),len(sh)/8,c.max()/len(sh),e/3,len(c)/8,len(np.unique(h[:,0]))/28,len(np.unique(h[:,1]))/256,*hd],np.float32)
def exact_scores(h,q,probes):
 qg,qc,_=partition(output(h,q));us=[];es=[]
 for j,x in enumerate(np.concatenate([probes,probes])):
  pg,pc,e=partition(output(h,x,1 if j<8 else None));us.append(utility(pg,pc,qg,qc));es.append(e)
 return np.asarray(us),np.asarray(es),len(qc)==1

def generate(split,start,stop):
 rng=np.random.default_rng((71010 if split=='train' else 71020)+start);G,R=(TRAIN_G,TRAIN_R) if split=='train' else (TEST_G,TEST_R)
 rows=[];features=[];states=[];labels=[];t0=time.monotonic()
 for i in range(start,stop):
  d=i%8+1;g=int(rng.choice(G));r=int(rng.choice(R));s=int(rng.choice([6,8,12]));dens=rng.choice([.1,.25,.5],size=2);x=(rng.random((2,4,4))<dens[:,None,None]).astype('uint8');y=evolve(x,g,r,1);xd=(rng.random((4,4))<.4).astype('uint8');yd=evolve(xd,g,r,d);q=(rng.random((s,s))<.5).astype('uint8');target=evolve(q,g,r,d);probes=(rng.random((8,S,S))<.5).astype('uint8');truth=[g,r,d];h=depth_candidates(candidate_rules(tables(x,y)),xd,yd);h=h[np.lexsort((h[:,2],h[:,1],h[:,0]))];assert (h==truth).all(1).any()
  seed=(170100 if split=='train' else 170200)+i;u,e,unique=exact_scores(h,q,probes);f=feat(h,q,probes,seed);state=statefeat(h,q,seed)
  features.append(f);states.append(state);labels.append(u)
  rows.append({'i':i,'x':x.tolist(),'y':y.tolist(),'xd':xd.tolist(),'yd':yd.tolist(),'q':q.tolist(),'target':target.tolist(),'truth':truth,'h':h.tolist(),'probes':probes.tolist(),'utility':u.tolist(),'entropy':e.tolist(),'unique':bool(unique),'random':int(rng.integers(16)),'sample_seed':seed})
 np.savez_compressed(P/f'{split}_{start}.npz',f=np.array(features),state=np.array(states),utility=np.array(labels),unique=np.array([r['unique'] for r in rows]),depth=np.array([r['truth'][2]-1 for r in rows]));(P/f'{split}_{start}.json').write_text(json.dumps(rows));print(split,start,stop,'seconds',round(time.monotonic()-t0,2),'mean_h',np.mean([len(r['h']) for r in rows]),flush=True)

if __name__=='__main__':generate(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
