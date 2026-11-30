import zipfile,hashlib,json,pathlib,sys,inspect,textwrap
import numpy as np,torch
from torch.nn import functional as F
from safetensors.torch import load_file
P=pathlib.Path(__file__).resolve().parent; S=P/'source'; S.mkdir(exist_ok=True)
a=pathlib.Path(sys.argv[1]); sha=lambda b:hashlib.sha256(b).hexdigest()
with zipfile.ZipFile(a) as z:
 manifest=json.loads(z.read('SHA256SUMS.json'))
 for n,h in manifest.items():
  b=z.read(n);assert sha(b)==h,n
  if n in ['model.py','experiment.py','panels.json','LOCK.json','parent-HH.json','parent-U.json','parent-HH.safetensors','parent-U.safetensors','REPORT.md','PROTOCOL.md'] or ('-joint-' in n and n.endswith(('weights.safetensors','predictions.json','receipt.json'))):
   p=S/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
print('manifest checked',len(manifest),flush=True)
sys.path.insert(0,str(S)); import experiment as ex
from model import scan,hard,D
from torch import nn
src=textwrap.dedent(inspect.getsource(ex.Thinking))
src=src.replace('class Thinking(', 'class Diagnostic(')
src=src.replace('for r in range(1,max(steps)+1):','''h0=h.clone(); rs0=list(rs); sd0=list(sd) if sd is not None else None
        ty,key,_=self.m.local(x,self.m.core.emb)[2];p0=hard(ty[:,-1:].softmax(-1));a0=hard(key[:,-1:].softmax(-1))
        for r in range(1,max(steps)+1):
            if self.mode=='reset_work':rs=list(rs0);sd=list(sd0) if sd0 is not None else None''')
src=src.replace('rd=rp[...,2:3];w=rp[...,1:2]+rp[...,3:4]', '''\n            if 'router' in self.mode:rp,addr=p0,a0
            rd=rp[...,2:3];w=rp[...,1:2]+rp[...,3:4]''')
src=src.replace('h=self.m.core.norm(h)',"if 'anchor' in self.mode:h=.5*h+.5*h0\n            h=self.m.core.norm(h)")
exec(src,globals()); (P/'adapter.py.txt').write_text(src)
torch.set_num_threads(1);torch.set_num_interop_threads(1)
MODES=['native','router','anchor','router_anchor','reset_work']
# Freeze protocol before execution: same archived 64 prefix families + fresh 64, exact baseline replay all archived families.
(P/'PROTOCOL.md').write_text('''# THINK-HH-U-002D: frozen diagnostic\nNo training. Recheck 106-entry source archive manifest; reload 12 joint-trained checkpoints. Full archived lookup panel baseline replay. Compare five four-step variants (unmodified loop, original-query role/address, 50% hidden anchor before final normalization, both, reset working recurrence and side state each iteration) on first 64 archived and fresh 64 lookup families (seed 2026112902). Full vocabulary. No answer labels or oracle information used by interventions. Assess strict pair accuracy and probability sensitivity to XOR-1 demonstration value changes. Fixed exploratory interventions, no promotion; same family and small sample, one historical pretraining seed, no new training or independent review.\n''')
old=json.loads((S/'panels.json').read_text())['lookup'];xx,yy,rr=ex.gen(np.random.default_rng(2026112902),64,'lookup');fresh={'x':xx.tolist(),'y':yy.tolist(),'records':rr};(P/'fresh_panel.json').write_text(json.dumps(fresh))
@torch.inference_mode()
def call(m,x):return torch.cat([m(a.flatten(0,1),(0,4))[4] for a in x.split(32)]).reshape(-1,2,256)
@torch.inference_mode()
def ev(m,x,y):
 z=call(m,x);alt=x.clone();alt[:,:,1:18:3]=((alt[:,:,1:18:3]-65)^1)+65;za=call(m,alt);p=z.argmax(-1);pa=za.argmax(-1);pr=z.softmax(-1);pra=za.softmax(-1);good=p==y
 return {'pairs':int(good.all(1).sum()),'answers':int(good.sum()),'query_changed':int((p[:,0]!=p[:,1]).sum()),'context_tv':float((pr-pra).abs().sum(-1).mean()/2),'query_tv':float((pr[:,0]-pr[:,1]).abs().sum(-1).mean()/2),'swap_pairs':int((good&(pa==((y-65)^1)+65)).all(1).sum()),'pred':p.tolist(),'swap_pred':pa.tolist()}
results=json.loads((P/'results.json').read_text()) if (P/'results.json').exists() else []; done={r['checkpoint'] for r in results if r['panel']=='fresh64'}; n=512*len(done)
for w in sorted(S.glob('runs/*/weights.safetensors')):
 if w.parent.name in done:continue
 rec=json.loads((w.parent/'receipt.json').read_text());assert sha(w.read_bytes())==rec['checkpoint_sha'];m=Diagnostic(ex.make(rec['kind'],rec['alpha']));m.load_state_dict(load_file(str(w)),strict=True);m.eval();m.mode='native';x=torch.tensor(old['x']);y=torch.tensor(old['y']);stored=json.loads((w.parent/'predictions.json').read_text())['lookup']['4'];p=call(m,x).argmax(-1).tolist();assert p==stored,w.parent.name;n+=len(p)*2
 for panel,d in [('archived64',old),('fresh64',fresh)]:
  x=torch.tensor(d['x'][:64]);y=torch.tensor(d['y'][:64]);r={'checkpoint':w.parent.name,'kind':rec['kind'],'alpha':rec['alpha'],'panel':panel,'modes':{}}
  for mode in MODES:m.mode=mode;r['modes'][mode]=ev(m,x,y)
  results.append(r)
 print(w.parent.name,'replayed',n,flush=True)
 (P/'results.json').write_text(json.dumps(results,separators=(',',':')))
summary=[]
for panel in ['archived64','fresh64']:
 for kind in ['HH','U']:
  for alpha in [0,2]:
   rows=[r for r in results if r['panel']==panel and r['kind']==kind and r['alpha']==alpha]
   for mode in MODES:
    a=[r['modes'][mode] for r in rows];summary.append({'panel':panel,'kind':kind,'alpha':alpha,'mode':mode,**{k:sum(r[k] for r in a) for k in ['pairs','answers','query_changed','swap_pairs']},**{k:float(np.mean([r[k] for r in a])) for k in ['context_tv','query_tv']}})
(P/'summary.json').write_text(json.dumps({'archive_sha256':hashlib.file_digest(a.open('rb'),'sha256').hexdigest() if False else hashlib.file_digest(pathlib.Path(sys.argv[1]).open('rb'),'sha256').hexdigest(),'manifest_verified':len(manifest),'checkpoints':12,'baseline_replay':n,'cells':len(results)*len(MODES),'summary':summary},indent=2))
print('completed',len(results)*len(MODES),'cells',flush=True)
