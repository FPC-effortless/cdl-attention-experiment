"""Native COG evidence-to-answer continuation; single fixed 360-step candidate."""
import collections,hashlib,json,math,random,re,statistics,sys,time,urllib.request
from pathlib import Path
import torch
from torch.nn import functional as F

SEED=9483; STEPS=360; B=8; W=576; MAX_Y=64
PIN='cb56547b116ef3e0cb5500d7b2001716f55982d5c034d278ea8b37fc78a154ed'
BASE='https://raw.githubusercontent.com/FPC-effortless/cdl-attention-experiment/4220b57e751ea1d50d2a9e2bec2eedf76fd980b7/research/cog-lm-context-002-paired/'
URL='https://rajpurkar.github.io/SQuAD-explorer/dataset/'
SOURCES={'tri_parent.py':(BASE+'tri_parent.py','954590745aae2ed3f0305af002850b24b2f384256aa9c0d1ec09b4b2f686ce24'),
 'train-v1.1.json':(URL+'train-v1.1.json','3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955'),
 'dev-v1.1.json':(URL+'dev-v1.1.json','95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9')}
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fetch(root):
 root.mkdir(parents=True,exist_ok=True)
 for name,(url,h) in SOURCES.items():
  p=root/name
  if not p.exists():
   b=urllib.request.urlopen(url,timeout=60).read();assert digest(b)==h,name
   x=p.with_suffix('.pending');x.write_bytes(b);x.replace(p)
  assert sha(p)==h,name
def tokenize(x):return x.lower().translate(str.maketrans('','', r'''!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~''')).split()
def norm(x):return [z for z in tokenize(x) if z not in ('a','an','the')]
def score(out,refs):
 a=norm(out);vals=[]
 for ref in refs:
  b=norm(ref);n=sum((collections.Counter(a)&collections.Counter(b)).values())
  vals.append((a==b,2*n/(len(a)+len(b)) if n else 0))
 return int(any(x for x,_ in vals)),max(y for _,y in vals)
def panel(raw):
 articles=json.loads(raw.read_bytes())['data'];rows=[]
 for d in articles:
  for p in d['paragraphs']:
   c=p['context'].encode()
   for q in p['qas']:
    # Admission is driven by the natural full paragraph length; no answer-dependent window selection.
    xb=b'Evidence: '+c+b'\n\nQuestion: '+q['question'].encode()+b'\nAnswer:'
    ys=sorted({x['text'].strip() for x in q['answers'] if x['text'].strip()})
    if len(xb)>W or not ys or any(not 1<=len(y.encode())<=MAX_Y or '\n' in y for y in ys):continue
    rows.append(dict(id=q['id'],article=d['title'],doc=c,prompt=xb,answers=ys))
 return rows
def enc(bs,dev):return torch.tensor([list(v) for v in bs],device=dev,dtype=torch.long)
def padded(v,n):return b'\n'*(n-len(v))+v
def item(row):
 x=padded(row['prompt'],W)
 a=b' '+row['answers'][0].encode()+b'\n'
 full=x+a+b'\n'*(MAX_Y+2-len(a))
 t=[-100]*(len(x)-1)+list(a)+[-100]*(MAX_Y+2-len(a))
 assert len(full)==len(t)+1
 return full[:-1],t
@torch.inference_mode()
def evaluate(m,rows,dev,mode='supplied'):
 out=[]
 for i in range(0,len(rows),16):
  group=rows[i:i+16]; x=[]
  for j,r in enumerate(group):
   if mode=='supplied':p=r['prompt']
   elif mode=='none':p=b'Question: '+r['prompt'].split(b'\n\nQuestion: ',1)[1]
   else:
    other=rows[(i+j+17)%len(rows)]
    p=b'Evidence: '+other['doc']+b'\n\nQuestion: '+r['prompt'].split(b'\n\nQuestion: ',1)[1]
    if len(p)>W:p=b'Evidence: '+other['doc'][:max(0,(W-10-len(r['prompt'].split(b'\n\nQuestion: ',1)[1])-12))]+b'\n\nQuestion: '+r['prompt'].split(b'\n\nQuestion: ',1)[1]
   x.append(padded(p,W))
  z,s=m(enc(x,dev),carry=True);y=[bytearray() for _ in group]
  for t in range(MAX_Y+2):
   pred=z[:,-1,:].argmax(-1)
   for a,v in zip(y,pred.tolist()):
    if v<256 and 10 not in a:a.append(v)
   if all(10 in a for a in y):break
   z,s=m(pred[:,None],state=s,carry=True)
  for a,r in zip(y,group):
   ans=bytes(a).split(b'\n')[0].decode(errors='replace')
   em,f1=score(ans,r['answers']);out.append(dict(id=r['id'],exact=em,f1=f1,output_sha256=digest(ans.encode())))
 return dict(n=len(out),exact=sum(r['exact'] for r in out),f1=statistics.mean(r['f1'] for r in out),rows=out)
def atomic(p,b):
 x=p.with_suffix(p.suffix+'.pending');x.write_bytes(b);x.replace(p)
def put(p,x):atomic(p,(json.dumps(x,indent=2)+'\n').encode())
def log(t,*x):print(t,*x,flush=True)
def run(root,parent,preflight=False):
 assert sha(parent)==PIN
 fetch(root);sys.path.insert(0,str(root.resolve()));import tri_parent as tri
 train=panel(root/'train-v1.1.json'); dev0=panel(root/'dev-v1.1.json')
 assert not {r['article'] for r in dev0}&{r['article'] for r in train}
 assert not {digest(r['doc']) for r in dev0}&{digest(r['doc']) for r in train}
 chosen=sorted(dev0,key=lambda r:digest(r['id'].encode()))[:192]
 assert len(chosen)==192
 rng=random.Random(SEED); draw=[[rng.randrange(len(train)) for _ in range(B)] for _ in range(STEPS)]
 meta=dict(parent_sha256=PIN,train_sha256=SOURCES['train-v1.1.json'][1],dev_sha256=SOURCES['dev-v1.1.json'][1],eligible_train=len(train),eligible_dev=len(dev0),dev_panel_sha256=digest(''.join(r['id'] for r in chosen).encode()),steps=STEPS,seed=SEED,batch=B,max_prompt=W,draw_sha256=digest(json.dumps(draw).encode()),runner_sha256=sha(Path(__file__)))
 log('GROUND_ADMISSION',json.dumps(meta))
 dev='cpu' if preflight else 'cuda';assert preflight or torch.cuda.is_available()
 torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
 m=tri.build('17m','H'*12,9301); ck=torch.load(parent,map_location='cpu',weights_only=True)
 assert ck['arm']=='native' and ck['steps']==320
 m.load_state_dict(ck['model'],strict=True);del ck;m.to(dev)
 opt=torch.optim.AdamW(m.parameters(),lr=2e-4,betas=(.9,.95),weight_decay=.01,fused=(dev=='cuda'))
 split=chosen[:16] if preflight else chosen
 if not preflight:
  m.eval();baseline=evaluate(m,split,dev);put(root/'BASELINE.json',baseline)
  log('GROUND_BASELINE',baseline['exact'],baseline['f1'])
 m.train(); apply=1 if preflight else STEPS
 for step,b in enumerate(draw[:apply],1):
  raw, labels=zip(*(item(train[j]) for j in b)); tokens=enc(raw,dev); y=torch.tensor(labels,device=dev)
  opt.param_groups[0]['lr']=2e-4*min(step/20,1)*(.2+.8*(1+math.cos(math.pi*max(0,step-20)/(STEPS-20)))/2)
  opt.zero_grad(set_to_none=True);z=m(tokens);loss=F.cross_entropy(z.flatten(0,1),y.flatten());loss.backward()
  grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
  opt.step()
  if step==1 or step%30==0:log('GROUND_STEP',step,loss.item(),grad.item())
  if not preflight and (step in (1,60,120,180,240,300,360)):
   p=root/'CANDIDATE.pt';tmp=p.with_suffix('.pending');torch.save(dict(model=m.state_dict(),step=step,meta=meta),tmp);tmp.replace(p)
   log('GROUND_CHECKPOINT',step,sha(p))
 if preflight: return log('GROUND_CPU_PREFLIGHT_ONLY',m.cfg.layers)
 m.eval(); measures={k:evaluate(m,split,dev,k) for k in ('supplied','none','unrelated')}
 out=dict(meta=meta,baseline=baseline,candidate=measures,checkpoint_sha256=sha(root/'CANDIDATE.pt'),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
 put(root/'COMPLETE.json',out)
 log('GROUND_COMPLETE',json.dumps({k:(v['exact'],v['f1'],v['n']) for k,v in measures.items()}),out['checkpoint_sha256'])
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('dir',type=Path);p.add_argument('weights',type=Path);p.add_argument('--preflight',action='store_true');a=p.parse_args()
 run(a.dir.resolve(),a.weights.resolve(),a.preflight)
