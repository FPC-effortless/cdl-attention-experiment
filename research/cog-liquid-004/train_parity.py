"""Check that training semantics are unmodified by inference-only repair."""
import argparse, json, torch, numpy as np
from pathlib import Path
import model, reference
from verify import check, digest

def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);args=p.parse_args();data=args.data/'valid.bin';x=torch.from_numpy(np.array(np.memmap(data,dtype='<u2',mode='r')[:129],dtype=np.int64))[None];rows=[]
 for arm in reference.SCHEDULES:
  torch.manual_seed(17);c,n=reference.fit(1700000,96,arm);a=reference.Model(c);b=model.Model(c);b.load_state_dict(a.state_dict());out=[]
  for m in (a,b):
   z,s=m(x[:,:64],carry=True);zz,ss=m(x[:,64:128],s,carry=True);loss=torch.nn.functional.cross_entropy(torch.cat((z,zz),1).flatten(0,1),x[:,1:].flatten());loss.backward();out.append((z,zz,ss,loss,[p.grad for p in m.parameters()]))
  check(*out);rows.append(dict(arm=arm,params=n,loss=out[0][3].item(),gradient_exact=True,carried_state_exact=True));print(rows[-1],flush=True)
 Path('train_parity.json').write_text(json.dumps(dict(held_out_sha256=digest(data),note='128-token diagnostic only, not pretraining',runs=rows),indent=2)+'\n')
if __name__=='__main__':main()
