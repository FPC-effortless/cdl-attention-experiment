import policy007 as p
from policy007 import *
import torch
from torch import nn
from torch.nn import functional as F
from collections import defaultdict
SEEDS=[7101,7102,7103]
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def load(split):
 a=[np.load(P/f'{split}_{i}.npz') for i in [0,256,512,768]];return {k:np.concatenate([x[k] for x in a]) for k in a[0].files}
def model(d,o):return nn.Sequential(nn.Linear(d,48),nn.GELU(),nn.Linear(48,48),nn.GELU(),nn.Linear(48,o))
def train():
 a=load('train');f=torch.tensor(a['f']);st=torch.tensor(a['state']);u=torch.tensor(a['utility'],dtype=torch.float32);un=torch.tensor(a['unique'],dtype=torch.float32);d=torch.tensor(a['depth'],dtype=torch.long);rows=[]
 for seed in SEEDS:
  torch.manual_seed(seed);rng=np.random.default_rng(seed);rank=model(f.size(-1),1);stop=model(st.size(-1),1);depth=model(st.size(-1),8);mods=[rank,stop,depth];opt=torch.optim.AdamW([t for m in mods for t in m.parameters()],lr=.002);hist=[]
  for step in range(400):
   ix=rng.integers(0,768,64);z=rank(f[ix]).squeeze(-1).sigmoid();s=stop(st[ix]).squeeze(-1);v=depth(st[ix]);# mask impossible depths using counts in features
   v=v.masked_fill(st[ix,-8:]==0,-1e9)
   loss=F.mse_loss(z,u[ix])+F.binary_cross_entropy_with_logits(s,un[ix])+F.cross_entropy(v,d[ix]);opt.zero_grad();loss.backward();opt.step()
   if step%100==99:hist.append(float(loss.detach()))
  with torch.no_grad():
   sv=stop(st[768:]).squeeze(-1).sigmoid().numpy();truth=a['unique'][768:];options=[]
   for th in np.r_[np.linspace(0,1,201),1.1]:
    pred=sv>=th;n=pred.sum();false=(pred&~truth).sum();
    if n==0 or false/n<=.02:options.append((int(n),-float(th),int(false)))
   n,nt,false=max(options);th=-nt
  torch.save({'rank':rank.state_dict(),'stop':stop.state_dict(),'depth':depth.state_dict(),'threshold':th},P/f'policy_{seed}.pt');rows.append({'seed':seed,'params':sum(x.numel() for m in mods for x in m.parameters()),'rank_params':sum(x.numel() for x in rank.parameters()),'train_presentations':400*64,'validation_stops':n,'validation_invalid':false,'threshold':th,'loss':hist});print(rows[-1],flush=True)
 (P/'training_summary.json').write_text(json.dumps(rows,indent=2))

def run_eval():
 a=load('test');rows=sum([json.loads((P/f'test_{i}.json').read_text()) for i in [0,256,512,768]],[]);mods={};depth_stats=[];st=torch.tensor(a['state']);
 for seed in SEEDS:
  ck=torch.load(P/f'policy_{seed}.pt',weights_only=True);r=model(a['f'].shape[-1],1);s=model(st.size(-1),1);d=model(st.size(-1),8)
  for m,k in [(r,'rank'),(s,'stop'),(d,'depth')]:m.load_state_dict(ck[k]);m.eval()
  mods[seed]=(r,s,d,ck['threshold'])
  with torch.no_grad():
   sv=s(st).squeeze(-1).sigmoid().numpy();ds=d(st).masked_fill(st[:,-8:]==0,-1e9).argmax(-1).numpy();decision=sv>=ck['threshold'];dep=ds==a['depth'];baseline=st[:,-8:].argmax(-1).numpy()==a['depth'];depth_stats.append(dict(seed=seed,n=len(rows),learned_depth_correct=int(dep.sum()),modal_depth_correct=int(baseline.sum()),learned_stops=int(decision.sum()),invalid_stops=int((decision&~a['unique']).sum()),unique_stops=int((decision&a['unique']).sum()),unique_n=int(a['unique'].sum()),threshold=ck['threshold']))
 (P/'depth_stop_summary.json').write_text(json.dumps(depth_stats,indent=2));print(depth_stats,flush=True)
 methods=['random','entropy','targeted','sample']+[f'learned_{s}' for s in SEEDS];results=[];orig=p.output;overall=time.monotonic()
 for rec in rows:
  h=np.array(rec['h']);q=np.array(rec['q'],np.uint8);target=np.array(rec['target'],np.uint8);probes=np.array(rec['probes'],np.uint8);truth=np.array(rec['truth']);i=rec['i'];rlog={}
  for method in methods:
   work=[0,0];start=time.perf_counter_ns()
   def measured(hh,x,d=None):
    work[0]+=len(hh);work[1]+=int(x.size*(hh[:,2].sum() if d is None else len(hh)*d));return orig(hh,x,d)
   p.output=measured
   ans=measured(h,q);g,c,_=partition(ans);idx=-1;keep=np.ones(len(h),bool)
   if len(c)>1:
    if method=='random':idx=rec['random'];z=measured(h,probes[idx%8],1 if idx<8 else None)
    elif method in ['entropy','targeted']:
     scores=[];opts=[]
     for j in range(MENU):
      zz=measured(h,probes[j%8],1 if j<8 else None);pg,pc,e=partition(zz);scores.append(e if method=='entropy' else utility(pg,pc,g,c));opts.append(zz)
     idx=int(np.argmax(scores));z=opts[idx]
    else:
     fs=feat(h,q,probes,rec['sample_seed']);score=fs[:,8]
     if method.startswith('learned') and len(h)>SAMPLE:
      with torch.no_grad():score=mods[int(method.split('_')[1])][0](torch.from_numpy(fs)).squeeze(-1).numpy()
     idx=int(np.argmax(score));z=measured(h,probes[idx%8],1 if idx<8 else None)
    obs=evolve(probes[idx%8],int(truth[0]),int(truth[1]),1 if idx<8 else int(truth[2]));keep=(z==obs).all((1,2));assert keep.any() and keep[(h==truth).all(1)].all()
   ids=np.flatnonzero(keep);cc=np.bincount(g[ids],minlength=len(c));pick=ids[np.flatnonzero(cc[g[ids]]==cc.max())[0]];unique=int((cc>0).sum())==1;correct=bool((ans[pick]==target).all());elapsed=(time.perf_counter_ns()-start)/1e6;p.output=orig
   rlog[method]={'correct':correct,'unique':unique,'false_unique':bool(unique and not correct),'retained':bool(keep[(h==truth).all(1)].all()),'probe':idx,'candidate_evals':work[0],'cell_updates':work[1],'ms':elapsed,'selected':h[pick].tolist(),'depth_modal':int(np.bincount(h[keep,2],minlength=9).argmax()),'depth_selected':int(h[pick,2]),'remaining':int(keep.sum())}
  results.append({'i':i,'truth':truth.tolist(),'initial_unique':bool(rec['unique']),'initial_n':len(h),'methods':rlog})
  if (i+1)%256==0:print('evaluated',i+1,round(time.monotonic()-overall,2),flush=True)
 summary={}
 for m in methods:
  a=[r['methods'][m] for r in results];n=len(a);corr=sum(x['correct'] for x in a);summary[m]={'n':n,'correct':corr,'unique':sum(x['unique'] for x in a),'false_unique':sum(x['false_unique'] for x in a),'retained':sum(x['retained'] for x in a),'probes':sum(x['probe']>=0 for x in a),'mean_candidate_evals':float(np.mean([x['candidate_evals'] for x in a])),'mean_cell_updates':float(np.mean([x['cell_updates'] for x in a])),'mean_ms':float(np.mean([x['ms'] for x in a])),'ms_per_correct':float(sum(x['ms'] for x in a)/corr),'cell_updates_per_correct':float(sum(x['cell_updates'] for x in a)/corr),'depth_modal_correct':sum(x['depth_modal']==r['truth'][2] for x,r in zip(a,results))}
 (P/'policy_predictions.json').write_text(json.dumps(results));(P/'policy_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='train':train()
 else:run_eval()
