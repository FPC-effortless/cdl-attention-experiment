import argparse,json,time,torch
from pathlib import Path
import experiment as e
P=Path(__file__).parent

def run(kind,seed,steps):
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(seed);name=f'{kind}_128_{seed}';m=e.Model(kind,128);o=torch.optim.AdamW(m.parameters(),lr=.0005);ck=torch.load(P/(name+'.pt'),weights_only=True,map_location='cpu');m.load_state_dict(ck['model']);o.load_state_dict(ck['optimizer']);start=ck['step'];assert start==600;curve=[];t=time.monotonic()
 for j in range(start,steps):
  m.train();r,y,q,qy,ini,ac,truth,change,mask=e.data(410000000+seed*10000+j,16,h=8);p=m.identify(r,y);yp=(m.basis(q)*p[:,None]).sum(-1);pr=e.rollout(m.basis,p,ini,ac);loss=(yp-qy).square().mean()+.25*(pr-truth).square().mean();o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);o.step()
  if j+1 in [800,1000,1200,steps]:
   ev=e.evaluate(m,411000+seed,n=96);curve.append({'step':j+1,'loss':float(loss.detach()),'dev':ev,'elapsed_s':time.monotonic()-t});print(name,j+1,ev['neural']['24'],flush=True);torch.save({'model':m.state_dict(),'optimizer':o.state_dict(),'step':j+1},P/'extended'/(name+'.pt'));(P/'extended'/(name+'.json')).write_text(json.dumps({'kind':kind,'seed':seed,'steps':j+1,'parameters':sum(p.numel() for p in m.parameters()),'curve':curve},indent=2))
 final={'kind':kind,'seed':seed,'steps':steps,'parameters':sum(p.numel() for p in m.parameters()),'curve':curve,'audit':e.evaluate(m,414000+seed,n=256),'ood':e.evaluate(m,415000+seed,n=256,ood=True)};(P/'extended'/(name+'.json')).write_text(json.dumps(final,indent=2));print('DONE',name,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('kind');p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,default=1200);a=p.parse_args();run(a.kind,a.seed,a.steps)
