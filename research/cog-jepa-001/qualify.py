"""Locked downstream QA transfer: one top-article passage, six chronological cutoffs."""
import argparse,collections as C,json,random
from pathlib import Path
import torch
from tokenizers import Tokenizer
import run
from train_jepa import ARMS,SEEDS,sha
@torch.inference_mode()
def rep(model,rows):
    dev=model.emb.weight.device
    for k in range(0,len(rows),32):
        rr=rows[k:k+32]; x=model.emb(torch.tensor([p[0] for p in rr],device=dev))
        for l in model.layers:x,_=l(x)
        x=model.norm(x)
        q=torch.stack([x[i,r[1]-1] for i,r in enumerate(rr)])
        m=torch.zeros(len(rr),run.N,dtype=torch.bool)
        for i,r in enumerate(rr):m[i,0]=True;m[i,r[1]:r[1]+len(r[2])]=True
        yield torch.cat((x,q[:,None].expand_as(x)),-1).to('cpu',dtype=torch.float16),m
def compare(meta,preds,control):
    js=[i for i,r in enumerate(meta) if r['kind']=='changed' and r['before'] is not None]
    st=[i for i,r in enumerate(meta) if r['kind']=='stable']
    both=lambda p,i:p[i]==meta[i]['answer'] and p[meta[i]['before']]==meta[meta[i]['before']]['answer']
    gs=C.defaultdict(list)
    per={}
    for s in SEEDS:
        a=preds[s];b=control[s]; z=[int(both(a,i))-int(both(b,i)) for i in js]
        for i,x in zip(js,z):gs[meta[i]['q']].append(x/len(SEEDS))
        per[s]=dict(pair_delta_pp=100*sum(z)/len(js),stable_delta_pp=100*sum((a[i]==meta[i]['answer'])-(b[i]==meta[i]['answer']) for i in st)/len(st))
    vals=[(sum(v),len(v)//len(SEEDS)) for v in gs.values()]
    rng=random.Random(511);z=[]
    for _ in range(3000):
        x=rng.choices(vals,k=len(vals));z.append(100*sum(a for a,_ in x)/sum(n for _,n in x))
    z.sort()
    return dict(per_seed=per,conditional_question_cluster_ci95_pp=[z[75],z[2924]],passes=all(v['pair_delta_pp']>=5 and v['stable_delta_pp']>=-1 for v in per.values()) and z[75]>0)
def main():
 p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('squad',type=Path);p.add_argument('qa_audit',type=Path);p.add_argument('clark',type=Path);p.add_argument('dwie_audit',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 if not torch.cuda.is_available():raise SystemExit('CUDA required for downstream qualification')
 torch.set_num_threads(4);a.out.mkdir(exist_ok=True,parents=True)
 for n,dg in json.loads(a.dwie_audit.read_text())['pinned_input_sha256'].items():assert run.sha(a.clark/n)==dg
 assert run.sha(a.squad)==json.loads(a.qa_audit.read_text())['filtered_squad_sha256']
 fits=json.loads((a.study/'FITS.json').read_text());assert len(fits['fits'])==9
 for s in SEEDS:
  ar=[x for x in fits['fits'] if x['seed']==s]
  assert {x['arm'] for x in ar}==set(ARMS)
  assert all(len({x[k] for x in ar})==1 for k in ('initial','matched_draws','steps','deploy_params'))
 tk=Tokenizer.from_file(str(a.study/'tokenizer.json'));assert run.sha(a.study/'tokenizer.json')==fits['tokenizer_sha256']
 tr,dv=run.sq(tk,a.squad); rows,meta=run.clark(tk,a.clark)
 raw=sorted({r['indices'][0] for r in meta if r['indices'][0] is not None}); score={}
 run.representations=rep; per={k:{} for k in ARMS}
 for rec in fits['fits']:
  f=a.study/rec['checkpoint'];assert run.sha(f)==rec['checkpoint_sha256']
  c=torch.load(f,weights_only=True,map_location='cpu'); mdl=run.Model(run.Config(**c['config']));mdl.load_state_dict(c['model']);mdl=mdl.cuda().eval()
  h,loss,ep=run.fit(mdl,tr,dv,rec['seed']); torch.save(h.state_dict(),a.out/f"head-{rec['seed']}-{rec['arm']}.pt")
  z=run.read(mdl,h,[rows[i] for i in raw]); by={i:v[0] for i,v in zip(raw,z)}
  ans=[by.get(r['indices'][0],'') for r in meta]
  per[rec['arm']][rec['seed']]=ans; key=f"{rec['seed']}-{rec['arm']}"
  score[key]=dict(qa_dev_loss=loss,qa_best_epoch=ep,metrics=run.metrics(meta,ans))
  with (a.out/(key+'.jsonl')).open('w') as o:
   for r,y in zip(meta,ans):o.write(json.dumps(dict(q=r['q'],cut=r['cut'],kind=r['kind'],before=r['before'],prediction_sha256=sha(y.encode()),exact=y==r['answer']))+'\n')
  print(key,score[key]['metrics']['changed'],flush=True)
 cmp={a:compare(meta,per['future_latent'],per[a]) for a in ('main','future_tokens')}
 (a.out/'QUALIFICATION.json').write_text(json.dumps(dict(mode='top1-only',score=score,compare=cmp,passes_quality_gate=all(v['passes'] for v in cmp.values()),deployment_cost_verified=False,persistent_writes_qualified=False),indent=2)+'\n')
if __name__=='__main__':main()
