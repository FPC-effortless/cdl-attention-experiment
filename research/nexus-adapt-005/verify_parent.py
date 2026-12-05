import ast, math, types, argparse
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from run import Model, ck, five, gru, SEEDS
def main():
 p=argparse.ArgumentParser();p.add_argument('natural_document',type=Path);args=p.parse_args()
 torch.set_num_threads(1)
 raw=args.natural_document.read_bytes()[:4096]; assert len(raw)>=2000
 x=torch.tensor(list(raw))[None]
 # Load only the class definitions. Do not run archived training code or corpus reads.
 src=Path('sources/a2/run.py').read_text()
 node=next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name=='Policy')
 arm={'nn':nn,'F':F,'torch':torch,'Model':lambda _:Model(),'a':types.SimpleNamespace(prior=Path('sources/a1')),'H':48,'math':math}
 exec(compile(ast.Module(body=[node],type_ignores=[]),'decay004','exec'),arm)
 source=Path('sources/a0/run.py').read_text()
 node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='Model')
 old={'nn':nn,'F':F,'torch':torch,'H':48,'D':12,'math':math}
 exec(compile(ast.Module(body=[node],type_ignores=[]),'reliability002','exec'),old)
 with torch.inference_mode():
  for seed in SEEDS:
   a=arm['Policy'](seed,'fixed',32).eval(); c=arm['Policy'](seed,'fixed',float('inf')).eval()
   b=ck(Model(),Path(f'sources/a1/base-{seed}.pt'))
   oldb=old['Model']('base');oldb.load_state_dict(b.state_dict());oldb.eval()
   s=t=u=hu=h=state=hb=None; err=[0.,0.,0.]
   for sub in x.split(96,1):
    z,h,state,_=five(a.base,sub,h,state)
    za,s,_=a(sub,s);zc,t,_=c(sub,t);zb,hb,_=gru(b,sub,hb);zz,u,_=oldb(sub,u)
    for i,(left,right) in enumerate(((za,z[3:4]),(zc,z[0:1]),(zb,zz))):
     err[i]=max(err[i],float((left-right).abs().max()))
   assert max(err)<1e-4
   print(seed,'maximum-logit-errors fixed,no-decay,GRU',err)
if __name__=='__main__':main()
