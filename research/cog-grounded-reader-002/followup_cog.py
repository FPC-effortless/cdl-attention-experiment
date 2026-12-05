"""No-training COG reading audit on authentic Quoref development paragraphs."""
import argparse,hashlib,json,sys,time,zipfile
from pathlib import Path
p=argparse.ArgumentParser()
for name in ('jepa_source','fits_zip','heads_zip','quoref_zip','output'):
 p.add_argument(name,type=Path)
p.add_argument('--wrong-context-map',type=Path,required=True)
p.add_argument('--batch',type=int,default=64)
a=p.parse_args()
sys.path.insert(0,str(a.jepa_source.resolve()))
import torch
from tokenizers import Tokenizer
import run

def sha(data):return hashlib.sha256(data).hexdigest()
@torch.inference_mode()
def read(model,head,rows):
 for k in range(0,len(rows),a.batch):
  rr=rows[k:k+a.batch]; x=model.emb(torch.tensor([r[0] for r in rr],device='cuda')); n=len(rr)
  loc=torch.arange(n,device='cuda'); start=torch.tensor([r[1] for r in rr],device='cuda')
  for layer in model.layers:x,_=layer(x)
  x=model.norm(x); q=x[loc,start-1]
  count=torch.tensor([len(r[2]) for r in rr],device='cuda')
  pp=torch.arange(run.N,device='cuda'); delta=pp[None,:]-pp[:,None]
  mask=(pp[None,:]>=start[:,None])&(pp[None,:]<(start+count)[:,None]); mask[:,0]=True
  z=head(torch.cat((x,q[:,None].expand_as(x)),-1).to(torch.float16),mask)
  valid=(pp[None,:]>=start[:,None])&(pp[None,:]<(start+count)[:,None])
  sc=(z[...,0,None]+z[:,None,:,1]).masked_fill(~(valid[:,:,None]&valid[:,None,:]&(delta>=0)&(delta<20)),-torch.inf)
  v,idx=sc.flatten(1).max(-1)
  for r,j,val in zip(rr,idx.tolist(),(v-z[:,0,:].sum(-1)).tolist()):
   lo,hi=divmod(j,run.N); offsets=r[2]
   l=offsets[lo-r[1]][0]; h=offsets[hi-r[1]][1]
   yield (val,r[3][l:h],l,h)
def main():
 if not torch.cuda.is_available(): raise SystemExit("CUDA is required for the planned nine-checkpoint replay")
 with zipfile.ZipFile(a.quoref_zip) as dz:
  raw=dz.read(next(n for n in dz.namelist() if n.endswith('/quoref-dev-v0.1.json')))
 data=json.loads(raw)
 a.output.mkdir(exist_ok=True,parents=True)
 with zipfile.ZipFile(a.fits_zip) as fits,zipfile.ZipFile(a.heads_zip) as heads:
  meta=json.loads(fits.read('FITS.json')); tok_raw=fits.read('tokenizer.json')
  assert sha(tok_raw)==meta['tokenizer_sha256'] and len(meta['fits'])==9
  t=Tokenizer.from_str(tok_raw.decode()); packets=[]; groups=[]
  wrong=json.loads(a.wrong_context_map.read_text())
  paras=[(i,p) for i,d in enumerate(data['data']) for p in d['paragraphs']]
  assert set(wrong)=={qa['id'] for _,p in paras for qa in p['qas']}
  loc={r:idx for k,(_,p) in enumerate(paras) for r,idx in [(qa['id'],k) for qa in p['qas']]}
  for article,doc in enumerate(data['data']):
   for para in doc['paragraphs']:
    for qa in para['qas']:
     ctx=para['context']; w=sorted(run.bestwindows(t,qa['question'],ctx),key=lambda x:-x[1])
     assert w
     lo=len(packets); packets.extend(run.packet(t,y,ctx) for y in w)
     end=len(packets); m=wrong[qa['id']]
     assert m['article']==paras[m['paragraph']][0] and m['article']!=article
     bad=paras[m['paragraph']][1]['context']
     ww=sorted(run.bestwindows(t,qa['question'],bad),key=lambda x:-x[1]); assert ww
     packets.extend(run.packet(t,y,bad) for y in ww)
     groups.append((article,qa['id'],loc[qa['id']],lo,end,len(packets),m['article']))
  for rec in meta['fits']:
   s,arm=rec['seed'],rec['arm']; name=f'{s}-{arm}'
   import io
   core=fits.read(rec['checkpoint']); hraw=heads.read(f'head-{name}.pt')
   assert sha(core)==rec['checkpoint_sha256']
   ck=torch.load(io.BytesIO(core),map_location='cpu',weights_only=True)
   mdl=run.Model(run.Config(**ck['config'])); mdl.load_state_dict(ck['model']); mdl.cuda().eval()
   h=run.Head(); h.load_state_dict(torch.load(io.BytesIO(hraw),map_location='cpu',weights_only=True)); h.cuda().eval()
   begin=time.perf_counter()
   pr=list(read(mdl,h,packets))
   with (a.output/f'{name}.jsonl').open('w') as f:
    for art,q,par,l,r,e,badart in groups:
     y=max(pr[l:r],key=lambda k:k[0]); bad=max(pr[r:e],key=lambda k:k[0])
     f.write(json.dumps(dict(id=q,article=art,paragraph=par,mismatch_article=badart,first=pr[l],all=y,mismatch=bad,n_windows=r-l))+'\n')
   print(json.dumps(dict(seed=s,arm=arm,head_sha256=sha(hraw),windows=len(pr),questions=len(groups),seconds=time.perf_counter()-begin,dev_sha256=sha(raw))),flush=True)
if __name__=='__main__':main()
