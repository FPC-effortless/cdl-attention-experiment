import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frozen import *
@torch.inference_mode()
def main():
 checks=[]
 for seed in (901,902,903):
  m=load_model(CHECK,'repair',seed);d=vb.dataset(126113,128);r=d['records'];q=d['query']
  for mode in ('normal','permutation','overflow','ties'):
   x=r.clone()
   if mode=='permutation':x=x[:,torch.randperm(16,generator=torch.Generator().manual_seed(11))]
   if mode=='overflow':x=x.repeat(1,3,1)
   if mode=='ties':x=x[:,:1].repeat(1,2,1)
   a=m(x,q);b,sel,c=query(m,prepare(m,x),q)
   assert torch.equal(sel,a.selected);assert torch.allclose(b,a.logits,atol=1e-5)
   assert c.shape[-1]==m.capacity*m.probe_count
   checks.append({'seed':seed,'mode':mode,'n':len(r),'selected_exact':True,'logits_max_error':float((a.logits-b).abs().max()),'candidate_slots':c.shape[-1]})
 (OUT/'qualification.json').write_text(json.dumps(checks,indent=2));print('Passed',len(checks),'panels')
main()
