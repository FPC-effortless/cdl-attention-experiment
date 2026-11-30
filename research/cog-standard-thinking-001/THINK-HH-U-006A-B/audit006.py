import json,time,collections
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from safetensors.torch import load_file
import bank006 as a,gate006 as b
P=a.P; SHA=a.SHA
# Independent fixed-stride parser for exactly the three documented syntaxes; only used by auditor.
def parse(x):
 s=bytes(np.asarray(x,dtype=np.uint8)).rstrip(b' ');sep=s[-1];n=4 if sep==59 else 5;assert sep in (59,33,46) and len(s)%n==0;d={};recs=[]
 for i in range(0,len(s),n):
  r=s[i:i+n];assert r[-1]==sep and 97<=r[0]<=104 and 97<=r[1]<=104 and 65<=r[-2]<=72
  if n==5:assert r[2]==(61 if sep==33 else 47)
  name=8*(r[0]-97)+r[1]-97;val=r[-2];d[name]=val;recs.append((name,val))
 return tuple(sorted(d.items())),recs

def qids(q):
 return [8*(int(z[1])-97)+int(z[2])-97 for z in q]
def key(x):return parse(x)[0]
def dataaudit():
 old=set();n=0
 for folder in ('tapes','extend_tapes','refine_tapes','invariance_tapes','confirm_tapes'):
  for f in (a.OLD/folder).glob('*.npz'):
   with np.load(f) as z:
    for k in ('x','ax','cx'):
     if k in z:
      old.update(key(x) for x in z[k]);n+=len(z[k])
 nprev=len(old);ntrain=0;nlabels=0
 for f in (P/'tapes').glob('train*.npz'):
  with np.load(f) as z:
   for k,yk in [('x','y'),('ax','ay')]:
    for x,q,y in zip(z[k],z['q'],z[yk]):
     d=dict(key(x));assert np.array_equal(y,[d[i] for i in qids(q)]);old.add(tuple(sorted(d.items())));ntrain+=1;nlabels+=2
 results={}
 for folder in ('tapes','gate_tapes'):
  if not (P/folder).exists():continue
  ne=0;nf=0;labels=0
  for f in sorted((P/folder).glob('*.npz')):
   if f.name.startswith('train'):continue
   nf+=1
   with np.load(f) as z:
    for x,cx,q,y,cy,rev in zip(z['x'],z['cx'],z['q'],z['y'],z['cy'],z['rev']):
     d,r=parse(x);d2,r2=parse(cx);qs=qids(q);assert len(set(qs))==2 and y[0]!=y[1];assert np.array_equal(y,[dict(d)[i] for i in qs]) and np.array_equal(cy,[dict(d2)[i] for i in qs]);assert d not in old and d2 not in old and d!=d2;old.add(d);old.add(d2);ne+=2;labels+=4
     assert bool(len(r)>len(d))==bool(rev);ix=[i for i,(v,w) in enumerate(zip(r,r2)) if v!=w];assert len(r)==len(r2) and len(ix)==1 and r[ix[0]][0]==r2[ix[0]][0]==qs[0] and ix[0]==max(i for i,v in enumerate(r) if v[0]==qs[0]);assert y[1]==cy[1] and y[0]!=cy[0]
  results[folder]=dict(new_tables=ne,labels=labels,panels=nf,overlap=0)
 return dict(prior_inputs=n,prior_unique=nprev,training_inputs=ntrain,training_labels=nlabels,eval=results)

def recalc(p,z):
 y=z['y'];cy=z['cy'];rev=z['rev'].astype(bool);good=p[:,0]==y;cg=p[:,1]==cy;pair=good.all(-1);cp=cg.all(-1)
 return dict(n=len(y),answers=int(good.sum()),pairs=int(pair.sum()),cf_pairs=int(cp.sum()),both_pairs=int((pair&cp).sum()),revision_pairs=int((pair&rev).sum()),n_revision=int(rev.sum()),unchanged_both=int((good[:,1]&cg[:,1]).sum()),erased_pairs=int((p[:,2]==y).all(-1).sum()),shuffled_pairs=int((p[:,3]==y).all(-1).sum()))

def serial(m,x):
 k,v,g,r=m.factors(x);n=m.nb;d=m.dim;M=torch.zeros(len(x),n,d,16);ar=torch.arange(len(x))
 for t in range(x.shape[1]):
  j=r[:,t].argmax(-1) if r is not None else torch.zeros(len(x),dtype=torch.long);kk=k[:,t].reshape(len(x),n,d)[ar,j];vv=v[:,t];err=vv-(kk[:,None,:]@M[ar,j])[:,0];gg=g[:,t];
  if isinstance(m,b.Gate) and m.gate:gg=(torch.logit(gg.clamp(1e-6,1-1e-6))+m.res_weight*err.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt().tanh()+m.res_bias).sigmoid()
  M[ar,j]+=kk[:,:,None]*(gg*err)[:,None,:]
 return M.flatten(1,2)
@torch.inference_mode()
def diagnostics(m,f):
 z=np.load(f);x=torch.tensor(z['x'],dtype=torch.long);q=torch.tensor(z['q'],dtype=torch.long);y=torch.tensor(z['y'],dtype=torch.long);out=[];route_c=[];gate_stability=[]
 for i in range(0,len(x),64):
  xx=x[i:i+64];qq=q[i:i+64];yy=y[i:i+64];M=m.acquire(xx);key,r=m.query(qq);raw=m.read(m.local(qq.flatten(0,1))[:,-1]).reshape(len(qq),2,64);zz=F.normalize(m.project(F.normalize(raw,dim=-1)),dim=-1);allv=torch.einsum('bqd,bndv->bqnv',zz,M.reshape(len(xx),m.nb,m.dim,16));allp=m.dec(allv).argmax(-1);actual=m.answer(M,qq).argmax(-1);ridx=r.argmax(-1);assert torch.equal(actual,allp.gather(-1,ridx.unsqueeze(-1)).squeeze(-1));ok=actual==yy;anyok=(allp==yy[:,:,None]).any(-1);out.append(torch.stack([ok,anyok],1).numpy());
  _,_,g,rw=m.factors(xx);_,_,gc,rc=m.factors(torch.tensor(z['cx'][i:i+64],dtype=torch.long));w=(g+gc)/2;route_c.append(torch.stack([(w.squeeze(-1)*(rw.argmax(-1)==rc.argmax(-1))).sum(-1),w.squeeze(-1).sum(-1)],-1).numpy())
 v=np.concatenate(out);w=np.concatenate(route_c);return dict(actual_pairs=int(v[:,0].all(-1).sum()),any_bank_pairs=int(v[:,1].all(-1).sum()),actual_answers=int(v[:,0].sum()),any_bank_answers=int(v[:,1].sum()),n=len(v),value_permutation_gate_weighted_route_agreement=float(w[:,0].sum()/w[:,1].sum()))

@torch.inference_mode()
def check_job(job):
 stage,p=job;torch.set_num_threads(1);r=json.loads((p/'result.json').read_text());assert SHA(p/'weights.safetensors')==r['sha'] and SHA(p/'resume.pt')==r['resume_sha'];folder='tapes' if stage=='A' else 'gate_tapes'
 if stage=='A':m,parent=a.make(r['arm'],r['seed']);arm=r['arm'];assert r['prefit_sha']==SHA(P/'PREFIT.json')
 else:m,parent=b.make(r['inv'],r['gate'],r['seed']);arm='b4';assert r['prefit_sha']==SHA(P/'GATE_PREFIT.json')
 assert parent==r['parent_sha'];m.load_state_dict(load_file(str(p/'weights.safetensors')),strict=True);m.eval();n=0;replay=0;di={};smax=0.;preds=np.load(p/'predictions.npz');routes=np.load(p/'routing.npz')
 for f in sorted((P/folder).glob('*.npz')):
  if f.name.startswith('train'):continue
  z=np.load(f);pred=preds[f.stem];rr=recalc(pred,z);assert all(r['metrics'][f.stem][k]==v for k,v in rr.items());n+=pred.size
  result,pp,dd=a.evalpanel(m,f,arm);assert np.array_equal(pp,pred) and np.array_equal(dd,routes[f.stem]),(stage,p,f);replay+=pp.size
  if isinstance(m,a.Bank) and f.stem in ['held-s0-8','held-s1-8','familiar-s0-24','familiar-s1-24']:
   xx=torch.tensor(z['x'][:16],dtype=torch.long);m1=m.acquire(xx);m2=serial(m,xx);smax=max(smax,float((m1-m2).abs().max()));assert torch.allclose(m1,m2,atol=3e-5,rtol=3e-5)
   if m.nb>1:di[f.stem]=diagnostics(m,f)
 return dict(stage=stage,name=p.name,prediction_values=n,replayed=replay,serial_max_error=smax,diagnostics=di)
if __name__=='__main__':
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 for name in ('PREFIT.json','GATE_PREFIT.json'):
  assert all(SHA(P/k)==v for k,v in json.loads((P/name).read_text()).items())
 d=dataaudit();print('DATA',d,flush=True)
 from concurrent.futures import ProcessPoolExecutor
 jobs=[('A',p.parent) for p in sorted((P/'runs').glob('*/result.json'))]+[('B',p.parent) for p in sorted((P/'gate_runs').glob('*/result.json'))];assert len(jobs)==36,len(jobs)
 with ProcessPoolExecutor(4) as pool:rows=list(pool.map(check_job,jobs))
 (P/'AUDIT.json').write_text(json.dumps(dict(data=d,rows=rows,checkpoints=len(rows),predictions=sum(x['prediction_values'] for x in rows),replayed=sum(x['replayed'] for x in rows),serial_max_error=max(x['serial_max_error'] for x in rows)),indent=2));print('DONE AUDIT',len(rows),sum(x['replayed'] for x in rows),max(x['serial_max_error'] for x in rows),flush=True)
