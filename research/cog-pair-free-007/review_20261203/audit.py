"""Independent engineering verification; no fitting or GPU measurements."""
import ast,base64,gzip,hashlib,importlib.util,json,sys,time
from pathlib import Path
import torch
root=Path(__file__).resolve().parents[2]
folder=root/'cog_pair_free_007';sys.path.insert(0,str(folder))
from pair_free_delta import serial_delta,affine_prefix_delta

def load(p,name):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
nativepath=root/'recovered/evidence/cog040_native_sparse_impl/reference/cog040_lr_bridge/model.py'
native=load(nativepath,'independent_native').delta
source=ast.parse((folder/'launch/run.py').read_text())
constants={n.targets[0].id:ast.literal_eval(n.value) for n in source.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('PAYLOAD','DIGEST')}
compressed=base64.b64decode(constants['PAYLOAD']);assert hashlib.sha256(compressed).hexdigest()==constants['DIGEST']
payload=json.loads(gzip.decompress(compressed));identities={}
for name,content in payload.items():
 local=nativepath if name=='native/model.py' else root/name
 assert content.encode()==local.read_bytes(),name
 identities[name]=hashlib.sha256(content.encode()).hexdigest()
torch.set_num_threads(1)
rows=[]
for seed,length,keys,values in [(84900,2,3,4),(84901,65,7,5),(84902,97,24,32)]:
 gen=torch.Generator().manual_seed(seed)
 k=torch.nn.functional.normalize(torch.randn(2,length,keys,generator=gen,dtype=torch.float64),dim=-1)
 q=torch.randn(2,length,keys,generator=gen,dtype=torch.float64)*.2
 v=torch.randn(2,length,values,generator=gen,dtype=torch.float64)
 beta=torch.rand(2,length,generator=gen,dtype=torch.float64)
 beta[:,::4]=0.;beta[:,1::4]=1.
 initial=torch.randn(2,keys,values,generator=gen,dtype=torch.float64)
 weights_y=torch.randn(2,length,values,generator=gen,dtype=torch.float64)
 weights_s=torch.randn(2,keys,values,generator=gen,dtype=torch.float64)
 def run(fn):
  leaves=[x.detach().clone().requires_grad_() for x in (k,v,q,beta,initial)]
  y,s=fn(*leaves)
  gradients=torch.autograd.grad((y*weights_y).sum()+(s*weights_s).sum(),leaves)
  return [y.detach(),s.detach(),*[x.detach() for x in gradients]]
 expected=run(native)
 for name,fn in [('serial',serial_delta),('affine_chunk7',lambda *xs:affine_prefix_delta(*xs,chunk=7)),('affine_chunk32',affine_prefix_delta)]:
  actual=run(fn);errors=[float((x-y).abs().max()) for x,y in zip(expected,actual)]
  assert max(errors)<1e-10,(name,errors)
  rows.append(dict(seed=seed,length=length,keys=keys,values=values,method=name,max_absolute_errors=dict(zip(('output','state','dk','dv','dq','dbeta','dinitial'),errors))))
result=dict(status='passed',scope='independent CPU arithmetic and payload audit; no GPU timing or model fit',torch=torch.__version__,cuda_available=torch.cuda.is_available(),source_payload_sha256=constants['DIGEST'],payload_files=identities,cases=rows,model_fits=0,optimizer_updates=0)
(folder/'review_20261203/VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(status='passed',payload_files=len(identities),cases=len(rows),max_error=max(max(c['max_absolute_errors'].values()) for c in rows))))
