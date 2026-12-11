import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frozen import *
@torch.inference_mode()
def main():
 out=[]
 for seed in (901,902,903):
  m=load_model(CHECK,'repair',seed)
  for held in (False,True):
   d=vb.dataset(126110+int(held),2500,held);good=0;err=0
   for i in range(0,len(d['answer']),128):
    r=d['records'][i:i+128];q=d['query'][i:i+128];old=m(r,q);new,ix,_=query(m,prepare(m,r),q)
    good+=int(ix.eq(old.selected).all(-1).sum());err=max(err,float((new-old.logits).abs().max()))
   assert good==10000 and err<1e-5
   out.append({'seed':seed,'withheld':held,'n':10000,'same_selection':good,'max_error':err});print(out[-1],flush=True)
 (OUT/'parity_final.json').write_text(json.dumps(out,indent=2))
main()
