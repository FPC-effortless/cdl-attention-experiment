"""Continue the exact audited 2400-step parents. Do not reinitialize weights or optimizer."""
import argparse, json, math, hashlib, pathlib, sys, time
import torch
P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'adm009'))
import experiment as e
def sha(p): return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--kind',required=True,choices=['cog','gqa','gru']);p.add_argument('--width',type=int,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--schedule',choices=['constant','cosine'],required=True);p.add_argument('--parent',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);p.add_argument('--steps',type=int,default=7200);a=p.parse_args()
 torch.manual_seed(a.seed);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 name=f'{a.kind}_{a.width}_{a.seed}';rows={v[0]:v[1:] for v in (line.split() for line in (P/'PARENT_SHA256.txt').read_text().splitlines())}
 artifact, ph,jh=rows[name];ckp=a.parent/(name+'.pt');jp=a.parent/(name+'.json')
 assert sha(ckp)==ph and sha(jp)==jh
 assert sha(P.parent/'adm009'/'experiment.py')=='7dccddbf09e09c0ba3e464ac5e142e2aab3de26f31363a8f60f6ad4d74c5ce6c'
 assert sha(P.parent/'adm009'/'model.py')=='eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8'
 parent=json.loads(jp.read_text());assert parent['steps']==2400 and parent['kind']==a.kind and parent['width']==a.width and parent['seed']==a.seed
 ck=torch.load(ckp,weights_only=True,map_location='cpu');assert ck['step']==2400
 m=e.Model(a.kind,a.width);m.load_state_dict(ck['model']);o=torch.optim.AdamW(m.parameters(),lr=.0005);o.load_state_dict(ck['optimizer'])
 assert sum(x.numel() for x in m.parameters())==parent['parameters']
 base=o.param_groups[0]['lr'];assert base==.0005
 a.out.mkdir(parents=True,exist_ok=True);curve=[];t=time.monotonic();result={'kind':a.kind,'width':a.width,'seed':a.seed,'schedule':a.schedule,'parent_artifact':int(artifact),'parent_checkpoint_sha256':ph,'parameters':parent['parameters'],'steps':2400,'curve':curve}
 # Hold terminal audits until final step. Use original dev panel throughout.
 for j in range(2400,a.steps):
  if a.schedule=='cosine':
   frac=(j-2400)/max(1,a.steps-2400-1)
   for pg in o.param_groups:pg['lr']=base*(.1+.9*(1+math.cos(math.pi*frac))/2)
  m.train();r,y,q,qy,ini,ac,truth,_,_=e.data(410000000+a.seed*10000+j,16,h=8);beta=m.identify(r,y);yp=(m.basis(q)*beta[:,None]).sum(-1);pr=e.rollout(m.basis,beta,ini,ac)
  loss=(yp-qy).square().mean()+.25*(pr-truth).square().mean();assert torch.isfinite(loss)
  o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);o.step()
  if j+1 in [2401,2800,3200,4000,4800,5600,6400,7200,a.steps]:
   ev=e.evaluate(m,411000+a.seed,n=96);curve.append({'step':j+1,'loss':float(loss.detach()),'lr':o.param_groups[0]['lr'],'dev':ev,'elapsed_s':time.monotonic()-t})
   result['steps']=j+1;torch.save({'model':m.state_dict(),'optimizer':o.state_dict(),'step':j+1},a.out/'checkpoint.tmp');(a.out/'checkpoint.tmp').replace(a.out/'checkpoint.pt')
   (a.out/'result.tmp').write_text(json.dumps(result,indent=2));(a.out/'result.tmp').replace(a.out/'result.json');print(name,a.schedule,j+1,ev['neural']['24'],flush=True)
 result['audit']=e.evaluate(m,420000+a.seed,n=512);result['ood']=e.evaluate(m,421000+a.seed,n=512,ood=True)
 (a.out/'result.json').write_text(json.dumps(result,indent=2));print('DONE',name,a.schedule,flush=True)
if __name__=='__main__': main()
