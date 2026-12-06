"""Engineering checks on the exact trained native parent and authentic WikiText."""
import argparse,copy,hashlib,json
from pathlib import Path
import torch
from torch.nn import functional as F
import train as paired
import tri_parent as parent
from slot_read import add_slot_reader

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('checkpoint',type=Path);ap.add_argument('articles',type=Path)
 ap.add_argument('out',type=Path); a=ap.parse_args()
 assert paired.digest(a.checkpoint)=='fe1b3995d2a064f3c4076bc989049ae05718abeaf80b515e7d6a0254bdc9e8b2'
 assert paired.digest(a.articles)=='3347bf23ce03e788044f237434fc41af369734532c64a8cc9186a2d62681c273'
 torch.set_num_threads(2)
 ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
 original=parent.build('17m','H'*12,9301).eval();original.load_state_dict(ck['model'])
 docs=[]
 with a.articles.open() as fp:
  for row in fp:
   raw=json.loads(row)['text'].encode()
   if len(raw)>=513:docs.append(list(raw[:513]))
   if len(docs)==16:break
 ids=torch.tensor(docs)
 hist=original.local(ids[:,:512],original.emb)[2][0].detach().argmax(-1)
 counts=torch.bincount(hist.flatten(),minlength=4).tolist()
 if not counts[2]: raise ValueError('Existing read role not active on engineering inputs')
 results={}
 x=ids[:2,:256]
 with torch.inference_mode(): ref,original_state=original(x,carry=True)
 for source in ('history','local'):
  model=copy.deepcopy(original); head=add_slot_reader(parent,model,source=source)
  with torch.inference_mode():
   z,s=model(x,carry=True); assert torch.equal(z,ref)
   assert all(torch.equal(i,j) for i,j in zip(original_state[0][0][:3],s[0][0][:3]))
   def flatten(obj):
    if isinstance(obj,torch.Tensor): return [obj]
    if isinstance(obj,(tuple,list)): return sum((flatten(i) for i in obj),[])
    return []
   assert [tuple(t.shape) for t in flatten(s)]==[tuple(t.shape) for t in flatten(original_state)]
   assert sum(t.numel()*t.element_size() for t in flatten(s))==sum(t.numel()*t.element_size() for t in flatten(original_state))
  model.train()
  for p in model.parameters():p.requires_grad_(False)
  head.weight.requires_grad_(True)
  z=model(x[:,:-1]); F.cross_entropy(z.flatten(0,1),x[:,1:].reshape(-1)).backward()
  g=float(head.weight.grad.norm())
  assert g>0 and torch.isfinite(head.weight.grad).all()
  model.eval()
  with torch.inference_mode():
   # Deterministic nonzero intervention for engineering, not trained weights or quality.
   head.weight.copy_(0.3*torch.randn(head.weight.shape,generator=torch.Generator().manual_seed(451)))
   now,s2=model(x,carry=True); assert not torch.equal(now,ref)
   assert all(torch.equal(i,j) for i,j in zip(original_state[0][0][:3],s2[0][0][:3]))
   _,carry=model(x[:,:123],carry=True); streamed,_=model(x[:,123:],state=carry,carry=True)
   discrepancy=float((now[:,123:]-streamed).abs().max())
   torch.testing.assert_close(now[:,123:],streamed,atol=2e-5,rtol=2e-5)
   # Mutating future bytes must not affect earlier predictions.
   other=x.clone();other[:,192:]=(other[:,192:]+1)%256
   future_gap=float((model(other)[:,:192]-now[:,:192]).abs().max())
   assert future_gap<=2e-5
  results[source]=dict(added_parameters=head.weight.numel(),added_state_bytes=0,zero_init_exact=True,
    first_layer_write_state_exact=True,read_gradient_norm=g,stream_logit_max_abs=discrepancy,causal_max_abs=future_gap)
 out=dict(source='16 real WikiText training articles',role_counts=counts,optimizer_updates=0,checks=results)
 a.out.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
