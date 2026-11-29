# Independent coordinate-index and bit-extraction implementation; no imports of experimental solver.
import numpy as np,json,itertools,time
from pathlib import Path
ROOT=Path(__file__).parent
A=dict(np.load(ROOT/'episodes.npz'));CS=dict(np.load(ROOT/'candidate_sets.npz'));rows=json.loads((ROOT/'exact_predictions.json').read_text());OFF=A['offsets'];PAIR=A['pairs'];N=len(rows)
def evolve(x,h):
 g,r,d=map(int,h);u,v=OFF[PAIR[g,0]];w,z=OFF[PAIR[g,1]];iy=np.arange(x.shape[-2]);ix=np.arange(x.shape[-1]);
 for _ in range(d):
  left=x[...,((iy-u)%len(iy))[:,None],((ix-v)%len(ix))[None,:]];right=x[...,((iy-w)%len(iy))[:,None],((ix-z)%len(ix))[None,:]];key=4*left+2*x+right;x=((r>>key)&1).astype(np.uint8)
 return x

def exact_set(i):
 x,y,xd,yd=A['x'][i],A['y'][i],A['xd'][i],A['yd'][i];ans=[]
 for g in range(28):
  # enumerate 256 rules without using evidence tables
  a,b=OFF[PAIR[g]];iy=np.arange(4);ix=np.arange(4)
  def keys(x):return 4*x[...,((iy-a[0])%4)[:,None],((ix-a[1])%4)[None,:]]+2*x+x[...,((iy-b[0])%4)[:,None],((ix-b[1])%4)[None,:]]
  k=keys(x);rr=np.arange(256);v=((rr[:,None,None,None]>>k[None])&1);rr=rr[(v==y).all((1,2,3))];z=np.broadcast_to(xd,(len(rr),4,4)).copy()
  for d in range(1,9):
   z=((rr[:,None,None]>>keys(z))&1).astype(np.uint8);ans.extend((g,int(r),d) for r in rr[(z==yd).all((1,2))])
 return set(ans)

def check_selected(i,rec,probes=None):
 h=rec['selected'];true=A['truth'][i];s=A['size'][i];q=A['q'][i,:s,:s];t=A['target'][i,:s,:s];z=evolve(q,h);assert bool((z==t).all())==rec['correct'];assert (evolve(A['x'][i],[h[0],h[1],1])==A['y'][i]).all();assert (evolve(A['xd'][i],h)==A['yd'][i]).all()
 p=rec.get('probe',-1)
 if p>=0:
  xp=probes[p%8];actual=evolve(xp,[true[0],true[1],1 if p<8 else true[2]]);pred=evolve(xp,[h[0],h[1],1 if p<8 else h[2]]);assert (actual==pred).all()
 assert not(rec['unique'] and not rec['correct'])
 return z

def main():
 t0=time.monotonic();n=0;reference={k:np.zeros_like(A['target']) for k in ['base','entropy']};nsets=0
 for i,r in enumerate(rows):
  h=A['truth'][i];s=A['size'][i];assert (evolve(A['q'][i,:s,:s],h)==A['target'][i,:s,:s]).all();assert (evolve(A['x'][i],[h[0],h[1],1])==A['y'][i]).all();assert (evolve(A['xd'][i],h)==A['yd'][i]).all()
  for k in ['base','geometry_given','depth_given','random','entropy']:
   z=check_selected(i,r[k],A['probes'][i]);n+=1
   if k in reference:reference[k][i,:s,:s]=z
  if i%32==0:
   cs=CS['h'][CS['offset'][i]:CS['offset'][i+1]];assert set(map(tuple,cs))==exact_set(i);nsets+=1
 print('primary target/demos/selection',N,n,'exact sets',nsets,flush=True)
 rp=np.load(ROOT/'replay_predictions.npz')['pred'];rmeta=json.loads((ROOT/'replay_summary.json').read_text());assert all(np.array_equal(v,reference[m['policy']]) for v,m in zip(rp,rmeta));print('continuous replay',len(rp)*N,flush=True)
 re=dict(np.load(ROOT/'ranking_evaluation.npz'));nrank=0
 for j,nam in enumerate(re['names']):
  for k,w in enumerate(re['ks']):
   chosen=re['selected'][j,k];count=re['counts'][j,k];ranking=re['ranks'][j];ret=(ranking[:,:w]==A['truth'][:,0,None]).any(1);assert np.array_equal(ret,count[:,0].astype(bool));assert np.array_equal(ret,count[:,1].astype(bool));assert np.array_equal(chosen[:,0]>=0,count[:,2].astype(bool));assert not np.any(count[:,5]!=(count[:,4].astype(bool)&~count[:,3].astype(bool)))
   for i in range(0,N,32):
    if chosen[i,0]<0:continue
    z=check_selected(i,{'selected':chosen[i],'correct':bool(count[i,3]),'unique':False});nrank+=1
 print('screening record checks',len(re['names'])*len(re['ks'])*N,'independent sampled selected outputs',nrank,flush=True)
 exn=0
 if (ROOT/'extension_predictions.json').exists():
  ep=dict(np.load(ROOT/'extension_probes.npz'));er=json.loads((ROOT/'extension_predictions.json').read_text());
  for r in er:
   for k in ['random','entropy','targeted']:check_selected(r['i'],r[k],ep[f"probes{r['size']}"][r['i']]);exn+=1
 print('extension selections',exn,flush=True)
 out={'targets_and_demos_verified':N,'primary_selections_verified':n,'independently_enumerated_complete_sets':nsets,'replay_verified':len(rp)*N,'screening_records_checked':len(re['names'])*len(re['ks'])*N,'screening_selected_outputs_sampled':nrank,'extension_selections_verified':exn,'seconds':time.monotonic()-t0};(ROOT/'audit.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
