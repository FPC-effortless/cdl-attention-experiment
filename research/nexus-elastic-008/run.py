import argparse,hashlib,json,math,random,statistics,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
N,T,B,H,D=160,96,12,48,12
decay=2**(-1/32)
SEEDS=(17,29,43)
MODES=('main','local','history')
# local/history names mean their branch was subject to identical sequence dropout.
AUX=.3

def sha(b):return hashlib.sha256(b).hexdigest()
class Net(nn.Module):
 def __init__(self):
  super().__init__()
  self.emb=nn.Embedding(256,H);self.rnn=nn.GRU(H,H,batch_first=True)
  self.key=nn.Linear(H,D);self.val=nn.Linear(H,D);self.proj=nn.Linear(D,H,bias=False)
  self.gate=nn.Linear(H+D+1,1);self.out=nn.Linear(H,256)

def forward(m,x,mode,state=None,mask=None):
 h0,M0,S0=(None,None,None) if state is None else state
 emb=m.emb(x);h,hn=m.rnn(emb,h0)
 if mode=='off':return m.out(h),(hn,None,None)
 v=m.val(emb)
 if mode=='local':r=v;den=torch.ones_like(v[:,:,:1]);M=S=None
 else:
  k=F.normalize(F.softplus(m.key(h)),dim=-1);u=k.unsqueeze(-1)*v.unsqueeze(-2)
  scale=torch.pow(torch.tensor(decay,dtype=h.dtype),torch.arange(1,x.shape[1]+1,dtype=h.dtype))[None,:,None]
  M=(u/scale.unsqueeze(-1)).cumsum(1);S=(k/scale).cumsum(1)
  if M0 is not None:M=M+M0[:,None];S=S+S0[:,None]
  M=M*scale.unsqueeze(-1);S=S*scale
  den=(S*k).sum(-1,keepdim=True).clamp_min(1e-6);r=torch.einsum('btd,btde->bte',k,M)/den
 g=torch.sigmoid(m.gate(torch.cat([h,r,den.log()],-1)));branch=g*m.proj(r)
 if mask is not None:branch=branch*mask
 return m.out(h+branch),(hn,None if M is None else M[:,-1].clone(),None if S is None else S[:,-1].clone())
class Core(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(256,H);self.rnn=nn.GRU(H,H,batch_first=True);self.out=nn.Linear(H,256)
 def forward(self,x,h=None):
  y,h=self.rnn(self.emb(x),h);return self.out(y),h

def corpus(args):
 base=json.loads(args.custody.read_text())
 train=[r for r in base['results'] if 'train' in r['split_tags']]
 train.sort(key=lambda r:sha(r['id'].encode())); tests=[r for r in base['results'] if 'test' in r['split_tags']]
 assert len(train)==702 and len(tests)==100
 result={k:[] for k in ('train','dev','dwie','news','technical')}; seen=set()
 def put(kind,id,b):
  h=sha(b)
  assert h not in seen
  seen.add(h); result[kind].append((sha(id.encode()),h,torch.tensor(list(b),dtype=torch.long)))
 for mode,rows in [('train',train[88:]),('dev',train[:88]),('dwie',tests)]:
  for r in rows:
   b=json.loads((args.dwie/(r['id']+'.json')).read_text())['content'].encode()
   assert hashlib.sha1(b).hexdigest()==r['expected_sha1']
   put(mode,r['id'],b)
 clark=args.clark.read_bytes()
 assert sha(clark)=='7cced9f9757b46aa277e42da7df52a75b2e1196fdcc771d323178554ea7bc43b'
 data=json.loads(clark)
 for u in sorted(data,key=lambda x:sha(x.encode())):
  b=data[u][min(data[u])]['source_text'].encode()[:8192]
  if len(b)<2 or sha(b) in seen:continue
  put('news',u,b)
  if len(result['news'])==48:break
 for p in sorted(args.technical.glob('*.txt')):put('technical',p.stem,p.read_bytes()[:32768])
 assert len(result['news'])==48 and len(result['technical'])==5
 return result

def draws(d,seed):
 g=torch.Generator().manual_seed(seed+4400)
 out=[]; h=hashlib.sha256()
 for _ in range(N):
  offsets=[]
  for i in torch.randint(len(d),(B,),generator=g).tolist():
   p=int(torch.randint(len(d[i][2])-T,(1,),generator=g))
   offsets.append((i,p))
  h.update(json.dumps(offsets).encode())
  out.append(torch.stack([d[i][2][j:j+T+1] for i,j in offsets]))
 return out,h.hexdigest()
def checksum(core):
 return sha(b''.join(t.detach().contiguous().numpy().tobytes() for t in core.state_dict().values()))
def fit(seed,mode,ds,scale):
 torch.manual_seed(seed); net=Net()
 deploy=lambda: {k:v for k,v in net.state_dict().items() if k.split('.')[0] in ('emb','rnn','out')}
 initial=sha(b''.join(t.detach().contiguous().numpy().tobytes() for t in deploy().values()))
 opt=torch.optim.AdamW(net.parameters(),lr=.002);mg=torch.Generator().manual_seed(seed+9999)
 log=[];active=set();masks=[];start=time.monotonic()
 for b in ds:
  opt.zero_grad(set_to_none=True)
  mask=(torch.rand((B,1,1),generator=mg)>=.5).float()
  masks+=mask.flatten().int().tolist()
  z,_=forward(net,b[:,:-1],'off' if mode=='main' else mode,mask=None if mode=='main' else mask)
  l=F.cross_entropy(z.flatten(0,1),b[:,1:].flatten());l.backward()
  active.update(k for k,v in net.named_parameters() if v.grad is not None)
  torch.nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step()
  log.append(float(l.detach()))
 spent=time.monotonic()-start
 path=Path('checkpoints')/f'{seed}-{mode}.pt';weights=deploy();torch.save(weights,path)
 return dict(seed=seed,mode=mode,init=initial,deploy_hash=sha(path.read_bytes()),
   mask_sha256=sha(bytes(masks)),dropped=sum(m==0 for m in masks),active_params=sum(p.numel() for k,p in net.named_parameters() if k in active),
   deploy_params=sum(x.numel() for x in weights.values()),elapsed_sec=spent,loss_trace=log)

@torch.inference_mode()
def evaluate(model,data):
 # All bytes in each untouched document; reset only on document boundaries.
 n=len(data)-1;h=None; b=0.
 for start in range(0,n,384):
  end=min(start+384,n);z,h=model(data[start:end][None],h)
  b+=float(F.cross_entropy(z[0],data[start+1:end+1],reduction='sum'))/math.log(2)
 return n,b

@torch.inference_mode()
def batch_eval(model,data):
 out=[];data=sorted(data,key=lambda row:len(row[2]))
 for start in range(0,len(data),12):
  group=data[start:start+12]; ids,_,seq=zip(*group)
  z=nn.utils.rnn.pad_sequence(seq,batch_first=True);length=torch.tensor([len(t)-1 for t in seq])
  h=None;bits=torch.zeros(len(seq),dtype=torch.float64)
  for i in range(0,z.shape[1]-1,384):
   j=min(i+384,z.shape[1]-1);log,h=model(z[:,i:j],h)
   ent=F.cross_entropy(log.transpose(1,2),z[:,i+1:j+1],reduction='none')
   bits+=(ent*(torch.arange(i,j)[None]<length[:,None])).sum(1,dtype=torch.float64)/math.log(2)
  for id,n,b in zip(ids,length.tolist(),bits.tolist()):out.append((id,n,b))
 return out

def summary(rows):
 agg={}
 for group in ('dev','dwie','news','technical'):
  subset=[r for r in rows if r['group']==group]
  def bpb(k,rs):
   v=[r for r in rs if r['mode']==k];return sum(r['bits'] for r in v)/sum(r['n'] for r in v)
  m={k:bpb(k,subset) for k in MODES}
  v={str(s):{k:bpb(k,[r for r in subset if r['seed']==s]) for k in MODES} for s in SEEDS}
  agg[group]=dict(mean_bpb=m,per_seed=v,n=sum(r['n'] for r in subset if r['seed']==17 and r['mode']=='main'))
  if group!='dev':
   dr={}
   for name in ('main','local'):
    cells={}
    for r in subset:
     if r['mode'] in (name,'history'):cells.setdefault((r['id'],r['seed']),{})[r['mode']]=(r['bits'],r['n'])
    d={}
    for (doc,s),v0 in cells.items():
     if doc not in d:d[doc]=[0.,0]
     d[doc][0]+=v0[name][0]-v0['history'][0];d[doc][1]+=v0[name][1]
    u=list(d.values()); rng=random.Random(107); bs=[]
    for _ in range(2000):
     b=rng.choices(u,k=len(u));bs.append(sum(x for x,_ in b)/sum(n for _,n in b))
    bs.sort();dr[name]=[bs[50],bs[1949]]
   agg[group]['history_gain_doc_bootstrap95']=dr
 return agg

def main():
 ap=argparse.ArgumentParser()
 for k in ('custody','dwie','clark','technical'):ap.add_argument('--'+k,type=Path,required=True)
 a=ap.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 Path('checkpoints').mkdir(exist_ok=True)
 data=corpus(a)
 manifests={k:[dict(id=i,sha256=h,bytes=len(z)) for i,h,z in v] for k,v in data.items()}
 print({k:len(z) for k,z in data.items()},flush=True)
 scale=torch.exp((-math.log(2)/32)*torch.arange(1,T+1)).view(1,T,1)
 fits=[];rows=[]
 for seed in SEEDS:
  batches,h=draws(data['train'],seed);init=set()
  for mode in MODES:
   t=fit(seed,mode,batches,scale);t['batches_sha256']=h;init.add(t['init']);fits.append(t)
   model=Core().eval();model.load_state_dict(torch.load(Path('checkpoints')/f'{seed}-{mode}.pt',weights_only=True))
   with torch.inference_mode():
    d=data['dwie'][0][2][:90];z,xh=model(d[None]);p,h1=model(d[:27][None]);q,h2=model(d[27:][None],h1)
    t['chunk_error']=float((torch.cat((p,q),1)-z).abs().max());assert t['chunk_error']<1e-4
    small=data['dwie'][:2]; b={i:(n,b) for i,n,b in batch_eval(model,small)}
    t['batch_error_bpb']=max(abs(b[i][1]-evaluate(model,d)[1])/(len(d)-1) for i,_,d in small)
    assert t['batch_error_bpb']<1e-4
   print('fit',seed,mode,t['elapsed_sec'],flush=True)
   for group in ('dev','dwie','news','technical'):
    for id,n,b in batch_eval(model,data[group]):
     rows.append(dict(seed=seed,mode=mode,group=group,id=id,n=n,bits=b))
  assert len(init)==1
  Path('FITS.json').write_text(json.dumps(fits,indent=2)+'\n')
  Path('per-document.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
 agg=summary(rows)
 costs={k:statistics.median([x['elapsed_sec'] for x in fits if x['mode']==k]) for k in MODES}
 report=dict(aggregate=agg,data_manifest=manifests,seconds_median=costs,torch=torch.__version__,targets_per_fit=N*T*B,updates_per_fit=N,params_deployed=fits[0]['deploy_params'],state_bytes=H*4)
 Path('RESULTS.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
