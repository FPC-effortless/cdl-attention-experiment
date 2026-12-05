import argparse, hashlib, json, math, random, statistics, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

def sha(x):return hashlib.sha256(x).hexdigest()
def readsha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
H,D=48,12
SEEDS=(17,29,43)
ARMS=('no_decay','gate_decay','content_decay','fixed_decay','reset96','gru')
class Model(nn.Module):
 def __init__(self):
  super().__init__()
  self.emb=nn.Embedding(256,H); self.rnn=nn.GRU(H,H,batch_first=True)
  self.key=nn.Linear(H,D);self.val=nn.Linear(H,D);self.proj=nn.Linear(D,H,bias=False);self.gate=nn.Linear(H+D+1,1);self.out=nn.Linear(H,256)

def accumulate(t,state,half):
 if half:
  scales=torch.exp((-math.log(2)/32)*torch.arange(1,t.shape[1]+1,dtype=t.dtype)).view(1,t.shape[1],*([1]*(t.ndim-2)))
  z=((t/scales).cumsum(1)+(state[:,None] if state is not None else 0))*scales
 else:z=t.cumsum(1)+(state[:,None] if state is not None else 0)
 return z,z[:,-1].contiguous()

def five(m,x,h,p=None,reset=True):
 p=[None]*4 if p is None else p
 e=m.emb(x);h,hn=m.rnn(e,h)
 k=F.normalize(F.softplus(m.key(h)),dim=-1);v=m.val(e)
 keyvalue=k.unsqueeze(-1)*v.unsqueeze(-2)
 M0,m0=accumulate(keyvalue,p[0],False); S0,s0=accumulate(k,p[1],False)
 M1,m1=accumulate(keyvalue,p[2],True); S1,s1=accumulate(k,p[3],True)
 d0=(S0*k).sum(-1,keepdim=True).clamp_min(1e-6)
 d1=(S1*k).sum(-1,keepdim=True).clamp_min(1e-6)
 R=[torch.einsum('btd,btde->bte',k,M0)/d0,torch.einsum('btd,btde->bte',k,M1)/d1]
 if reset:
  mr,_=accumulate(keyvalue,None,True);sr,_=accumulate(k,None,True)
  dr=(sr*k).sum(-1,keepdim=True).clamp_min(1e-6);rr=torch.einsum('btd,btde->bte',k,mr)/dr
 rr_all=[R[0],R[0],R[1],R[1]]+([rr] if reset else [])
 dd_all=[d0,d1,d0,d1]+([dr] if reset else [])
 hc=h.expand(len(rr_all),-1,-1);r=torch.cat(rr_all,dim=0);d=torch.cat(dd_all,dim=0);g=torch.sigmoid(m.gate(torch.cat((hc,r,d.log()),-1)))
 return m.out(hc+g*m.proj(r)),hn,[m0,s0,m1,s1],g

def gru(m,x,h):
 e=m.emb(x);h,hn=m.rnn(e,h)
 k=F.normalize(F.softplus(m.key(h)),dim=-1); r=m.val(e)*k*math.sqrt(D)
 g=torch.sigmoid(m.gate(torch.cat((h,r,torch.zeros_like(k[:,:,:1])),-1)))
 return m.out(h+g*m.proj(r)),hn,g

def init_data(root,args):
 seen=set();docs=[]
 def add(group,key,b,source):
  sid=sha(key.encode());digest=sha(b)
  if digest in seen or len(b)<2:return
  seen.add(digest);docs.append((group,sid,b,source))
 cust=json.loads(args.dwie_custody.read_text())
 for x in sorted((v for v in cust['results'] if 'test' in v['split_tags']),key=lambda v:v['id']):
  p=args.dwie/(x['id']+'.txt'); b=p.read_bytes()
  assert hashlib.sha1(b).hexdigest()==x['expected_sha1']
  add('dwie',p.name,b,'Official DWIE test, original-text SHA-1 checked')
 assert sum(s[0]=='dwie' for s in docs)==100
 assert readsha(args.clark)=='7cced9f9757b46aa277e42da7df52a75b2e1196fdcc771d323178554ea7bc43b'
 data=json.loads(args.clark.read_text())
 for u in sorted(data,key=lambda x:sha(x.encode())):
  k=min(data[u]);b=data[u][k]['source_text'].encode()[:8192]
  add('news',u,b,'CLARK first available source by URL hash')
  if sum(s[0]=='news' for s in docs)==48:break
 assert sum(s[0]=='news' for s in docs)==48
 for p in sorted((root/'docs/technical').glob('*.txt')):
  add('technical',p.stem,p.read_bytes()[:32768],p.with_suffix('.url').read_text().strip())
 assert sum(s[0]=='technical' for s in docs)>=4
 return docs

def ck(model,path):
 model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));return model.eval()
def loss(z,y):
 return F.cross_entropy(z.transpose(1,2),y[None].expand(z.shape[0],-1),reduction='none').sum(-1)/math.log(2)
def test_chunks(m,raw):
 x=torch.tensor(list(raw[:96]),dtype=torch.long)[None]
 w,_,_,_=five(m,x,None,reset=False);p=h=None;chunks=[]
 for a in x.split([11,23,62],dim=1):
  zz,h,p,_=five(m,a,h,p,reset=False);chunks.append(zz)
 return float((w-torch.cat(chunks,dim=1)).abs().max())
def main():
 pa=argparse.ArgumentParser();pa.add_argument('--dwie',type=Path,required=True);pa.add_argument('--dwie-custody',type=Path,required=True);pa.add_argument('--clark',type=Path,required=True);a=pa.parse_args()
 root=Path(__file__).resolve().parent
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 raw=Path(root/'sources/a2/out/results.json');old=json.loads(raw.read_text()); docs=init_data(root,a)
 prev={r['sha256'] for k in ('transcript_manifest','fresh_manifest') for r in old[k]}
 assert not prev&{sha(b) for _,_,b,_ in docs}
 records=[];checks={};cksum={}
 manifest=[dict(group=g,id=i,bytes=len(b),sha256=sha(b),source=s) for g,i,b,s in docs]
 start=time.monotonic()
 with torch.inference_mode():
  for seed in SEEDS:
   p=root/f'sources/a1/carry384-{seed}.pt'; pb=root/f'sources/a1/base-{seed}.pt'
   assert readsha(p)==old['config']['prior_checkpoint_sha256'][str(seed)]
   cksum[str(seed)]=dict(carry=readsha(p),base=readsha(pb))
   model=ck(Model(),p);base=ck(Model(),pb)
   checks[str(seed)]=test_chunks(model,docs[0][2]);assert checks[str(seed)]<1e-4
   for group,ident,raw,source in docs:
    d=torch.tensor(list(raw),dtype=torch.long);h=state=hb=None; sm=torch.zeros(6,dtype=torch.float64); gm=torch.zeros(6,dtype=torch.float64);n=len(d)-1
    for i in range(0,n,96):
     x=d[i:min(i+96,n)][None];y=d[i+1:i+1+x.shape[1]]
     z,h,state,g=five(model,x,h,state);zb,hb,gb=gru(base,x,hb)
     sm+=loss(torch.cat((z,zb),0),y).to(torch.float64);gm+=torch.cat((g,gb),0).sum((1,2)).to(torch.float64)
    records.append(dict(seed=seed,group=group,id=ident,n=n,bpb=dict(zip(ARMS,(sm/n).tolist())),mean_gate=dict(zip(ARMS,(gm/n).tolist()))))
   print(seed,'scored',len(records),'elapsed',time.monotonic()-start,flush=True)
  agg={}
  for group in ('dwie','news','technical','all'):
   rows=[r for r in records if group=='all' or r['group']==group]
   m=lambda rows,k:sum(r['n']*r['bpb'][k] for r in rows)/sum(r['n'] for r in rows)
   vals={k:m(rows,k) for k in ARMS}
   gg={k:sum(r['n']*r['mean_gate'][k] for r in rows)/sum(r['n'] for r in rows) for k in ARMS}
   agg[group]=dict(n_targets_per_seed=sum(r['n'] for r in rows if r['seed']==17),mean_bpb=vals,mean_gate=gg,
       seed_delta={str(seed):m([r for r in rows if r['seed']==seed],'no_decay')-m([r for r in rows if r['seed']==seed],'fixed_decay') for seed in SEEDS},
       effects=dict(content=vals['no_decay']-vals['content_decay'],gate=vals['no_decay']-vals['gate_decay'],
       interaction=vals['content_decay']+vals['gate_decay']-vals['no_decay']-vals['fixed_decay'],total=vals['no_decay']-vals['fixed_decay']))
   bag={}
   for r in rows:bag.setdefault(r['id'],[]).append(r)
   u=[(sum(r['n']*(r['bpb']['no_decay']-r['bpb']['fixed_decay']) for r in b),sum(r['n'] for r in b)) for b in bag.values()]
   rng=random.Random(107); dd=[]
   for i in range(2000):
    q=rng.choices(u,k=len(u));dd.append(sum(x for x,_ in q)/sum(y for _,y in q))
   dd.sort();agg[group]['bootstrap95_decay_gain']=[dd[50],dd[1949]]
 result=dict(aggregate=agg,model_checks=checks,checkpoint_sha256=cksum,data_manifest=manifest,
   history_archive_hashes={p.name:readsha(p) for p in sorted((root/'sources').glob('*.zip'))},torch=torch.__version__,elapsed_sec=time.monotonic()-start)
 (root/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
 (root/'per-document.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in records))
if __name__=='__main__':main()
