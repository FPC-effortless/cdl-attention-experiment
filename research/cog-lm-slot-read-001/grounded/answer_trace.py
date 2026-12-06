"""Frozen native COG answer trace: exact training draws and the locked SQuAD DEV panel."""
import argparse,collections,hashlib,json,math,random,re,statistics,sys
from pathlib import Path
import torch
from torch.nn import functional as F
import grounded_train as g
import tri_parent as tri

PIN_C='688b75cc3f11a518b90b5551e741cdfb1453ab58538d30b07350fc23a1c7c757'
def enc(bs,d):return torch.tensor([list(x) for x in bs],device=d)
def sha(bs):return hashlib.sha256(bs).hexdigest()
def loader(p,k,d):
 assert g.sha(p)==(g.PIN if k=='parent' else PIN_C)
 ck=torch.load(p,map_location='cpu',weights_only=True)
 assert (ck['arm'],ck['steps'])==('native',320) if k=='parent' else (ck['step']==360 and ck['meta']['parent_sha256']==g.PIN)
 m=tri.build('17m','H'*12,9301);m.load_state_dict(ck['model'],strict=True)
 return m.to(d).eval()
def contrast_panel(rows,bank):
 packed=[]
 for i,r in enumerate(rows):
  true=r['doc']; n=len(true); start=r['prompt'].find(b'\n\nQuestion: ')
  assert r['prompt'][:start]==b'Evidence: '+true
  question=r['prompt'][start:]
  bans=[' '+' '.join(g.tokenize(x))+' ' for x in r['answers']]
  for d in range(1,len(bank)+1):
   b=bank[(17*(i+1)+d)%len(bank)]
   if b['article']==r['article'] or len(b['doc'])<n:continue
   clip=b['doc'][:n].decode('utf-8',errors='ignore').encode()
   clip=b' '*(n-len(clip))+clip
   norm=' '+' '.join(g.tokenize(clip.decode()))+' '
   if any(v in norm for v in bans):continue
   break
  else:raise RuntimeError('No same-length unrelated paragraph')
  prompts=dict(good=r['prompt'],wrong=b'Evidence: '+clip+question, blank=b'Evidence: '+b' '*n+question)
  assert len(set(map(len,prompts.values())))==1
  assert all(x[start:]==question for x in prompts.values())
  packed.append(dict(id=r['id'],article=r['article'],ref=r['answers'],prompt=prompts,wrong_sha=sha(clip)))
 return packed
@torch.inference_mode()
def trace(m,rows,d):
 result=[dict(id=r['id'],article_sha=sha(r['article'].encode()),wrong_sha=r['wrong_sha']) for r in rows]
 for i in range(0,len(rows),16):
  block=rows[i:i+16]; metas=result[i:i+16]
  ys=[x['ref'][0].encode() for x in block]
  yy=enc([(b' '+y+b'\n').ljust(66,b'\n') for y in ys],d)
  for mode in ('good','wrong','blank'):
   xs=enc([g.padded(x['prompt'][mode],g.W) for x in block],d)
   raw=m(torch.cat((xs,yy[:,:-1]),1))[:,g.W-1:]
   losses=-raw.float().log_softmax(-1).gather(-1,yy[...,None]).squeeze(-1)
   for j,r in enumerate(metas):
    n=len(ys[j]);l=losses[j].tolist(); delim=raw[j,0].argmax().item()
    r[mode]=dict(content_nll=sum(l[1:n+1]),content_bytes=n,space_nll=l[0],newline_nll=l[n+1],first_content_rank=int((raw[j,1]>raw[j,1,yy[j,1]]).sum().item())+1,prior_argmax=delim)
  x=enc([g.padded(r['prompt']['good'],g.W) for r in block],d)
  z,s=m(x,carry=True); seq=[bytearray() for _ in block]; terminated=[False]*len(block)
  for step in range(66):
   pred=z[:,-1].argmax(-1)
   for j,v in enumerate(pred.tolist()):
    if terminated[j]:continue
    if v==10:terminated[j]=True
    elif v<256:seq[j].append(v)
   if all(terminated):break
   z,s=m(pred[:,None],state=s,carry=True)
  for j,r in enumerate(metas):
   decoded=seq[j].decode(errors='replace'); em,f1=g.score(decoded,block[j]['ref'])
   r['greedy']=dict(exact=em,f1=f1,raw_bytes=len(seq[j]),trimmed_bytes=len(decoded.strip().encode()),newline=terminated[j],out_hash=sha(seq[j]),first_byte=seq[j][0] if seq[j] else None)
 if any(not math.isfinite(r[k]['content_nll']) for r in result for k in ('good','wrong','blank')):raise ValueError('Non-finite scores')
 return result
def summary(rs):
 n=len(rs); denom=sum(r['good']['content_bytes'] for r in rs)*math.log(2)
 return dict(n=n,content_bpb={k:sum(r[k]['content_nll'] for r in rs)/denom for k in ('good','wrong','blank')},
  evidence_bpb={k:sum(r[k]['content_nll']-r['good']['content_nll'] for r in rs)/denom for k in ('wrong','blank')},
  positive_evidence_rows=sum(r['good']['content_nll']<r['wrong']['content_nll'] for r in rs),first_content_rank_median=statistics.median(r['good']['first_content_rank'] for r in rs),
  space_nll=statistics.mean(r['good']['space_nll'] for r in rs),newline_nll=statistics.mean(r['good']['newline_nll'] for r in rs),
  greedy_exact=sum(r['greedy']['exact'] for r in rs),greedy_f1=statistics.mean(r['greedy']['f1'] for r in rs),greedy_empty=sum(r['greedy']['trimmed_bytes']==0 for r in rs),
  greedy_short_le_2=sum(r['greedy']['trimmed_bytes']<=2 for r in rs),greedy_stopped=sum(r['greedy']['newline'] for r in rs),greedy_length_median=statistics.median(r['greedy']['trimmed_bytes'] for r in rs),distinct_greedy=len({r['greedy']['out_hash'] for r in rs}))
def ci(x,w,groups):
 group=collections.defaultdict(lambda:[0.,0.])
 for v,z,g0 in zip(x,w,groups):group[g0][0]+=v;group[g0][1]+=z
 rng=random.Random(637); vals=list(group.values()); s=[]
 for _ in range(5000):
  draw=rng.choices(vals,k=len(vals))
  s.append(sum(x0 for x0,_ in draw)/sum(y0 for _,y0 in draw))
 s.sort();return [sum(x)/sum(w),s[124],s[4874],len(vals)]
def main(a):
 root=Path(__file__).resolve().parent
 g.fetch(root); train=g.panel(root/'train-v1.1.json'); dev_pool=g.panel(root/'dev-v1.1.json')
 dev=sorted(dev_pool,key=lambda r:sha(r['id'].encode()))[:192]
 assert sha(''.join(r['id'] for r in dev).encode())=='22a1b18be359eb36c0bb26397ebf6a5f02530ded6e765ac7cb42844df3c5d64b'
 rng=random.Random(g.SEED);draw=[[rng.randrange(len(train)) for _ in range(g.B)] for _ in range(g.STEPS)]
 assert sha(json.dumps(draw).encode())=='f440b591899262ec6f8fe589d755636128a5be727f14f36f4fd9ed935ebd454c'
 ctr=collections.Counter(i for row in draw for i in row)
 seen=[train[i] for i in sorted(ctr,key=lambda i:sha(train[i]['id'].encode()))[:96]]
 repeat=[train[i] for i in sorted((i for i in ctr if ctr[i]>=2),key=lambda i:sha(train[i]['id'].encode()))[:48]]
 # One cohort is randomly selected by ID from all actual draws, one from at-least-two exposures.
 def donors(filename):
  articles=json.loads((root/filename).read_bytes())['data']
  return [dict(article=a['title'],doc=p['context'].encode()) for a in articles for p in a['paragraphs']]
 train_bank=donors('train-v1.1.json'); dev_bank=donors('dev-v1.1.json')
 groups={'seen':contrast_panel(seen,train_bank), 'repeated':contrast_panel(repeat,train_bank),'dev':contrast_panel(dev,dev_bank)}
 torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
 out=dict(device=a.device,torch=str(torch.__version__),sha256=dict(parent=g.PIN,candidate=PIN_C),cohort_sha={k:sha(''.join(r['id'] for r in rows).encode()) for k,rows in groups.items()},runs={})
 for k,p in [('parent',a.parent),('candidate',a.candidate)]:
  model=loader(p,k,a.device);out['runs'][k]={}
  for group,rows in groups.items():
   y=trace(model,rows,a.device);s=summary(y);out['runs'][k][group]=dict(summary=s,rows=y)
   a.out.write_text(json.dumps(out,indent=2)+'\n')
   print(k,group,json.dumps(s),flush=True)
 out['paired']={}
 for k,rows in groups.items():
  x,y=[out['runs'][m][k]['rows'] for m in ('parent','candidate')]
  assert [r['id'] for r in x]==[r['id'] for r in y]
  w=[r['good']['content_bytes']*math.log(2) for r in x]
  good=[b['good']['content_nll']-a['good']['content_nll'] for a,b in zip(x,y)]
  prefer=lambda r:r['wrong']['content_nll']-r['good']['content_nll']
  out['paired'][k]=dict(candidate_minus_parent_good_bpb=ci(good,w,[r['article'] for r in rows]),candidate_evidence_bpb=ci([prefer(b) for b in y],w,[r['article'] for r in rows]),candidate_minus_parent_evidence_bpb=ci([prefer(b)-prefer(a) for a,b in zip(x,y)],w,[r['article'] for r in rows]))
 a.out.write_text(json.dumps(out,indent=2)+'\n')
 print('TRACE_DONE',json.dumps(out['paired']),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('parent',type=Path);p.add_argument('candidate',type=Path);p.add_argument('out',type=Path);p.add_argument('--device',default='cpu');main(p.parse_args())
