"""Inference only; equal-byte news windows, identical suffix, saved/restored native state."""
import argparse,hashlib,io,json,math,re,statistics,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
from panel import norm
HOME=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(HOME/'cog-slot-inputs'),str(HOME/'cog-slot-read-001')]
import tri_parent as tri
from slot_read import add_slot_reader
WEIGHTS=HOME/'cog-slot-read-001/foreground'
ARMS=('native','local','history')
PINS=dict(native='cb56547b116ef3e0cb5500d7b2001716f55982d5c034d278ea8b37fc78a154ed',local='e41cd3b3a49a1fd677642ff081a0bc48db9d266afee576efbea5d0c9983d9534',history='7af52ebed166bef3dd8a5d9ff642107d4f87a2c42a14088aae5aedb2ff7059a1')
def enc(xs,d):return torch.tensor([list(s) for s in xs],dtype=torch.long,device=d)
def edit(fn,s):return tuple(edit(fn,v) for v in s) if isinstance(s,tuple) else None if s is None else fn(s)
def load(arm,d):
 p=WEIGHTS/f'COG-SLOT-READ-001-{arm}-weights.pt'
 with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==PINS[arm]
 m=tri.build('17m','H'*12,9301)
 if arm!='native':add_slot_reader(tri,m,source=arm)
 c=torch.load(p,map_location='cpu',weights_only=True)
 assert (c['arm'],c['seed'],c['steps'])==(arm,9481,320)
 m.load_state_dict(c['model'],strict=True)
 return m.to(d).eval()
def restore(s,d):
 b=io.BytesIO()
 torch.save(edit(lambda x:x.detach().cpu().clone(),s),b)
 b.seek(0)
 return torch.load(b,map_location=d,weights_only=True)
def pick(m,z,st,answer,d):
 batch=z.size(0); scores=[]
 for a in answer:
  ids=enc([a.encode()]*batch,d)
  logits=z
  if ids.size(1)>1:
   t=m(ids[:,:-1],state=st)
   logits=torch.cat((z,t),dim=1)
  losses=F.cross_entropy(logits.transpose(1,2).float(),ids,reduction='none')
  scores.append(-losses.mean(dim=1))
 return torch.stack(scores,dim=1).cpu().tolist()
def greedy(m,z,st):
 seq=[bytearray() for _ in range(z.size(0))]
 for _ in range(48):
  pred=z[:,-1,:].argmax(-1)
  for s,n in zip(seq,pred.tolist()):
   if n<256:s.append(n)
  if all(b'\n' in s for s in seq):break
  z,st=m(pred[:,None],state=st,carry=True)
 return [bytes(s).split(b'\n')[0].decode('utf-8',errors='replace') for s in seq]
def correct(out,ans):
 a=norm(ans).strip(); t=norm(out).strip()
 return t==a or t.startswith(a+' ')
@torch.inference_mode()
def evaluate(m,r,d,i):
 evidence=[x.encode() for x in r['evidence']]
 filler=r['filler'].encode(); prompt=('\n\n'+r['q']+'\nAnswer: ').encode()
 assert all(len(x)==512 for x in evidence) and len(filler)==512
 rows={}
 for mode in ('near','far','reset'):
  pre=[x+(b'\n\n'+filler if mode=='far' else b'') for x in evidence]
  st=None
  if mode!='reset':
   _,st=m(enc(pre,d),carry=True)
   st=restore(st,d)
  z,qs=m(enc([prompt]*2,d),state=st,carry=True)
  parity=None
  if i<3 and mode!='reset':
   direct=m(enc([x+prompt for x in pre],d))
   parity=(direct[:,-len(prompt):]-z).abs().max().item()
   assert parity < (0.003 if d=='cuda' else 0.0002),parity
  z=z[:,-1:]
  s=pick(m,z,qs,r['answer'],d)
  g=greedy(m,z,qs) if mode!='reset' else ['','']
  if mode=='reset':
   assert max(abs(u-v) for u,v in zip(*s))<1e-5,s
   s=[s[0],s[0]]
  rows[mode]=dict(scores=s,parity=parity,greedy_correct=[correct(out,answer) for out,answer in zip(g,r['answer'])],stale_after=correct(g[1],r['answer'][0]),output_sha256=[hashlib.sha256(x.encode()).hexdigest() for x in g])
 return dict(id=r['id'],**rows)
@torch.inference_mode()
def latency(models,d,r):
 assert d=='cuda'; import random
 dev=torch.cuda.get_device_name(); feed=enc([r['filler'].encode()+r['filler'].encode()],d)
 sym=enc([b' '],d); states={k:restore(m(feed,carry=True)[1],d) for k,m in models.items()}
 def call(k):
  st=states[k]; m=models[k]
  torch.cuda.synchronize(); t=time.perf_counter_ns()
  for _ in range(64): _,st=m(sym,state=st,carry=True)
  torch.cuda.synchronize(); return (time.perf_counter_ns()-t)/64/1e6
 for k in models:
  for _ in range(3):call(k)
 logs={k:[] for k in models}; rng=random.Random(9481)
 for _ in range(24):
  ks=list(models);rng.shuffle(ks)
  for k in ks:logs[k].append(call(k))
 return dict(gpu=dev,torch=torch.__version__,batch=1,prefill_bytes=1024,decode_steps=64,ms_per_byte=logs,p50={k:statistics.median(v) for k,v in logs.items()},p95={k:sorted(v)[math.ceil(.95*len(v))-1] for k,v in logs.items()})
def summary(rows):
 out={}
 for k in ('near','far','reset'):
  sub=[r[k] for r in rows]
  margins=[(r['scores'][0][0]-r['scores'][0][1],r['scores'][1][0]-r['scores'][1][1]) for r in sub]
  out[k]=dict(paired=sum(x>0 and y<0 for x,y in margins),side_correct=[sum(x>0 for x,y in margins),sum(y<0 for x,y in margins)],direction=sum(x>y for x,y in margins),mean_preference_shift=statistics.mean(x-y for x,y in margins),free_paired=sum(all(r['greedy_correct']) for r in sub),free_sides=[sum(r['greedy_correct'][i] for r in sub) for i in range(2)],free_stale_after=sum(r['stale_after'] for r in sub),max_parity=max((r['parity'] or 0) for r in sub))
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('panel',type=Path);p.add_argument('out',type=Path);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--latency-only',action='store_true');a=p.parse_args()
 torch.set_num_threads(2); torch.set_float32_matmul_precision('highest')
 meta=json.loads(a.panel.read_text()); rows=meta.pop('rows')
 assert len(rows)==38 and meta['ids_sha256']=='00eceb5c39ba1d3d9b76d31b705c9f219e2641cb51245e9d562207884d5847fe'
 if a.latency_only:
  out=latency({k:load(k,a.device) for k in ARMS},a.device,rows[0]);a.out.write_text(json.dumps(out,indent=2));print(out)
 else:
  out=dict(panel=meta,device=a.device,torch=torch.__version__,weights=PINS,runs={})
  for k in ARMS:
   m=load(k,a.device)
   results=[evaluate(m,r,a.device,i) for i,r in enumerate(rows)]
   out['runs'][k]=dict(summary=summary(results),rows=results)
   a.out.write_text(json.dumps(out,indent=2)+'\n')
   print(k,out['runs'][k]['summary'],flush=True)
