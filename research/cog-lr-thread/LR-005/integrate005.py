from acquisition005 import Assoc,GRU,Attn,TEST,SEEDS
from grid005 import *
import numpy as np,torch,json,time
ROOT=Path(__file__).parent

def raw(x,y):
 k=np.stack([patches(x,a) for a in range(4)]).reshape(4,-1);b=((k[...,None]>>np.array([2,1,0]))&1);return np.concatenate([b,np.broadcast_to(y.flatten()[None,:,None],(4,y.size,1))],-1).astype('float32')
def make():
 rng=np.random.default_rng(65101);e=[]
 for d in DEPTHS:
  for j in range(256):
   a=int(rng.integers(4));r=int(rng.choice(TEST));s=int(rng.choice([6,8,12]));p=float(rng.choice([.1,.25,.5]));x=(rng.random((4,4))<p).astype('uint8');q=(rng.random((s,s))<.5).astype('uint8');y=evolve(x,a,RULES[r],1);e.append(dict(a=a,r=r,s=s,d=d,x=x,y=y,q=q,t=evolve(q,a,RULES[r],d),probes=(rng.random((8,4,4))<.5).astype('uint8'),random=int(rng.integers(8))))
 return e
@torch.no_grad()
def pred(model,x):
 shape=x.shape;xx=torch.from_numpy(x.reshape(-1,shape[-2],4));p=[]
 for b in xx.split(128):p.append((model(b,hard=True) if isinstance(model,Assoc) else model(b)).argmax(-1))
 return torch.cat(p).numpy().reshape(-1,4,8)
def score(m,e):
 h=candidates(m);true=256*e['a']+e['r'];r=dict(hypotheses=len(h),truth_retained=bool(true in h),empty=len(h)==0,exact=False,certified=False,false_certainty=False,selected=-1)
 if len(h):
  i,z,c,_=modal(h,output(h,e['q'],e['d']));r.update(selected=i,exact=bool(np.array_equal(z,e['t'])),certified=c==1,false_certainty=c==1 and not np.array_equal(z,e['t']))
 return r

def run():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);e=make();x=np.stack([raw(z['x'],z['y']) for z in e]);exact=np.stack([partial(z['x'],z['y']) for z in e]);truths=[candidates(t) for t in exact];mems={k:Memory(k) for k in ['HH','U']};records=[];out=[]
 for kind,seed in [('symbolic',0)]+[(k,s) for s in SEEDS for k in ['assoc','gru','attention','assoc_aux']]:
  t0=time.monotonic();model=None
  if kind!='symbolic':model=Assoc() if 'assoc' in kind else GRU() if kind=='gru' else Attn();model.load_state_dict(torch.load(ROOT/f'acq_{kind}_{seed}.pt',weights_only=True));model.eval()
  p0=exact if model is None else pred(model,x);raw2=[];exact2=[];probe=[];pre=[]
  for i,(m,z) in enumerate(zip(p0,e)):
   h=candidates(m);s=score(m,z);pre.append(s);pidx=-1
   if s['empty']:pidx=z['random']
   elif not s['certified']:pidx=choose(h,output(h,z['q'],z['d']),z['probes'])[0]
   probe.append(pidx);xp=z['probes'][pidx] if pidx>=0 else z['x'];yp=evolve(xp,z['a'],RULES[z['r']],1) if pidx>=0 else z['y'];raw2.append(np.concatenate([x[i],raw(xp,yp)],1));exact2.append(combine(exact[i],partial(xp,yp)))
  exact2=np.stack(exact2);p1=exact2 if model is None else pred(model,np.stack(raw2));post=[score(m,z) for m,z in zip(p1,e)];pidx=np.array(probe);p1[pidx<0]=p0[pidx<0];post=[pre[i] if pidx[i]<0 else post[i] for i in range(len(e))];
  def summ(rows,p,ref):return {**{k:sum(z[k] for z in rows) for k in ['exact','certified','false_certainty','empty','truth_retained']},'table_correct':int((p==ref).all(-1).sum()),'candidate_set_correct':sum(np.array_equal(candidates(a),candidates(b)) for a,b in zip(p,ref)),'n':len(rows)}
  result=dict(arch=kind,seed=seed,initial=summ(pre,p0,exact),active=summ(post,p1,exact2),probes=int((pidx>=0).sum()),fallback=sum(r['empty'] for r in pre),native={})
  if 'assoc' in kind:
   for k,mem in mems.items():
    mem.ingest(np.concatenate([p0,p1]));b0=np.stack([mem.decode(m) for m in p0]);b1=np.stack([mem.decode(m) for m in p1]);result['native'][k]={'initial_tables_preserved':int((b0==p0).all(-1).sum()),'active_tables_preserved':int((b1==p1).all(-1).sum()),'initial_candidate_sets_preserved':sum(np.array_equal(candidates(a),candidates(b)) for a,b in zip(b0,p0)),'active_candidate_sets_preserved':sum(np.array_equal(candidates(a),candidates(b)) for a,b in zip(b1,p1)),'active_exact':sum(score(b,z)['exact'] for b,z in zip(b1,e))}
  result['seconds']=time.monotonic()-t0;records.append(result);np.savez_compressed(ROOT/f'int_{kind}_{seed}.npz',initial=p0,active=p1,probe=pidx,initial_exact=np.array([z['exact'] for z in pre]),active_exact=np.array([z['exact'] for z in post]),initial_selected=np.array([z['selected'] for z in pre]),active_selected=np.array([z['selected'] for z in post]));(ROOT/'integration_summary.json').write_text(json.dumps(records,indent=2));print(result,flush=True)
 np.savez_compressed(ROOT/'integration_episodes.npz',x=np.stack([z['x'] for z in e]),y=np.stack([z['y'] for z in e]),q=np.stack([np.pad(z['q'],((0,12-z['s']),(0,12-z['s']))) for z in e]),target=np.stack([np.pad(z['t'],((0,12-z['s']),(0,12-z['s']))) for z in e]),probes=np.stack([z['probes'] for z in e]),hidden=np.array([[z['a'],z['r'],z['d'],z['s'],z['random']] for z in e]))
if __name__=='__main__':run()
