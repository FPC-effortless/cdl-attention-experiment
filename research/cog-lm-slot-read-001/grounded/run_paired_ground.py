"""One locked GPU pair to test whether wrong-evidence training fixes native COG answer collapse."""
import argparse,collections,hashlib,json,random,sys
from pathlib import Path
import torch
import grounded_train as g
import answer_trace as diag
import paired_objective as p
STEPS=240
B=4
SEED=9491
NATIVE_ROLLING_SHA='da274a54bde412f27f48258898ad64a21b62c8c92595118b3997b8dd75913b2a'
TENSOR_SHA='0ff7916976663c993cb819b760f8e6ed05c15d9628884f942aaeb2610eccf252'
def native_state(path):
 digest=g.sha(path)
 assert digest in (g.PIN,NATIVE_ROLLING_SHA),digest
 obj=torch.load(path,map_location='cpu',weights_only=True)
 if digest==g.PIN: assert obj['arm']=='native' and obj['steps']==320
 else: assert obj['meta']['phase']=='native' and obj['step']==320
 model=obj['model'];h=hashlib.sha256()
 for k in sorted(model):
  x=model[k].detach().cpu().contiguous()
  h.update(k.encode()+bytes([0])+str(x.dtype).encode()+bytes([0])+str(tuple(x.shape)).encode()+bytes([0]))
  h.update(x.numpy().tobytes())
 assert h.hexdigest()==TENSOR_SHA
 return model,digest
def write(root,k,name,x):g.put(root/k/name,x)
def run(root,parent):
 assert torch.cuda.is_available()
 parent_state,container_sha=native_state(parent)
 print("GROUND_PAIR_PARENT",container_sha,TENSOR_SHA,flush=True)
 root.mkdir(parents=True,exist_ok=True)
 g.fetch(Path(g.__file__).resolve().parent)
 src=Path(g.__file__).resolve().parent
 train=g.panel(src/'train-v1.1.json'); dev=g.panel(src/'dev-v1.1.json')
 assert len(train)==10091 and len(dev)==1054
 assert not {r['article'] for r in dev}&{r['article'] for r in train}
 assert not {diag.sha(r['doc']) for r in dev}&{diag.sha(r['doc']) for r in train}
 chosen=sorted(dev,key=lambda r:diag.sha(r['id'].encode()))[:192]
 assert diag.sha(''.join(r['id'] for r in chosen).encode())=='22a1b18be359eb36c0bb26397ebf6a5f02530ded6e765ac7cb42844df3c5d64b'
 rng=random.Random(SEED);orig_draw=[[rng.randrange(len(train)) for _ in range(B)] for _ in range(STEPS)]
 selected=sorted({i for b in orig_draw for i in b}); j={k:i for i,k in enumerate(selected)}
 rows=[train[i] for i in selected]; draws=[[j[k] for k in b] for b in orig_draw]
 def bank(name):
  return [dict(article=a['title'],doc=pp['context'].encode()) for a in json.loads((src/name).read_bytes())['data'] for pp in a['paragraphs']]
 contrast=diag.contrast_panel(rows,bank('train-v1.1.json')); dev_contrast=diag.contrast_panel(chosen,bank('dev-v1.1.json'))
 torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
 meta=dict(parent=g.PIN,actual_container=container_sha,parent_tensors=TENSOR_SHA,steps=STEPS,batch=B,seed=SEED,draw=diag.sha(json.dumps(orig_draw).encode()),train_negative_digest=diag.sha(''.join(row['wrong_sha'] for row in contrast).encode()),test_untouched=True,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),source_sha256={n:g.sha(src/n) for n in ('grounded_train.py','answer_trace.py','paired_objective.py','run_paired_ground.py')},absolute_gate=48,gain_both_controls=39)
 g.put(root/'LOCKED_PROTOCOL.json',meta)
 for arm in ('matched_ce','evidence_margin'):
  path=root/arm;path.mkdir(exist_ok=True)
  m=diag.tri.build('17m','H'*12,9301);m.load_state_dict(parent_state,strict=True);m.to('cuda');torch.manual_seed(SEED)
  opt=torch.optim.AdamW(m.parameters(),lr=2e-4,betas=(.9,.95),weight_decay=.01,fused=True)
  records=[]
  def trace(i,loss,ce,sep,grad):
   rec=dict(step=i,loss=loss,ce=ce,separation=sep,grad=grad);records.append(rec)
   print('GROUND_PAIR_STEP',arm,json.dumps(rec),flush=True)
   if i in (1,60,120,180,240):
    ck=path/'weights.pt'; t=ck.with_suffix('.pending')
    torch.save(dict(model=m.state_dict(),step=i,arm=arm,meta=meta),t); t.replace(ck)
    print('GROUND_PAIR_CHECKPOINT',arm,i,g.sha(ck),flush=True)
  p.fit(m,opt,rows,contrast,draws,'cuda',arm,trace)
  m.eval()
  # Equal-footing decode on the same raw-text controls; no reference answer enters generation.
  measures={k:g.evaluate(m,chosen,'cuda',k) for k in ('supplied','none','unrelated')}
  q=diag.trace(m,dev_contrast,'cuda')
  summ=diag.summary(q)
  write(root,arm,'COMPLETE.json',dict(arm=arm,meta=meta,trace=records,checkpoint_sha256=g.sha(path/'weights.pt'),measures=measures,evidence_trace=summ,evidence_rows=q))
  print('GROUND_PAIR_COMPLETE',arm,json.dumps({k:(v['exact'],v['f1'],v['n']) for k,v in measures.items()}),json.dumps(summ),flush=True)
  del opt,m
 print('GROUND_PAIR_DONE',flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('parent',type=Path);o=a.parse_args()
 run(o.root.resolve(),o.parent.resolve())
