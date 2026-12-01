import argparse,json,sys
from pathlib import Path
import torch,numpy as np
from decode_audit import panels,sha
@torch.inference_mode()
def main():
 a=argparse.ArgumentParser();a.add_argument('--source',required=True);a.add_argument('--runs',required=True);a.add_argument('--out',required=True);args=a.parse_args();src=Path(args.source).resolve();sys.path.insert(0,str(src));from pixel_v2 import PixelCOG,caption_ids;from procedural import COLORS,SHAPES;torch.set_num_threads(1);d=np.load(src/'procedural.npz');caps=json.loads((src/'captions.json').read_text());pan=panels(d);results=[]
 for run in sorted(Path(args.runs).iterdir()):
  cfg=json.loads((run/'config.json').read_text());m=PixelCOG(cfg['arm'],ff=cfg['ff'],colors=19,variant='mean_factor');m.eval()
  for step in (96,192):
   s=run/str(step);rec=json.loads((s/'metrics.json').read_text());assert sha(s/'model.pt')==rec['checkpoint_sha256'];m.load_state_dict(torch.load(s/'model.pt',weights_only=True,map_location='cpu'));row=dict(run=run.name,step=step,checkpoint_sha256=rec['checkpoint_sha256'])
   def pred(strings):
    c=torch.tensor([caption_ids(x,48) for x in strings]);return torch.cat([m(torch.full((len(cc),256),19),cc).softmax(-1) for cc in c.split(8)])
   for key,ids in pan.items():
    texts=[caps[i] for i in ids];h=[int(d['attrs'][i,1]) for i in ids];sh=[int(d['attrs'][i,0]) for i in ids];hp=[(j+1)%6 for j in h];sp=[(j+1)%6 for j in sh];hc=[COLORS[j]+' '+t.split(' ',1)[1] for t,j in zip(texts,hp)];sc=[t.replace(SHAPES[j]+',',SHAPES[k]+',',1) for t,j,k in zip(texts,sh,sp)];z=pred(texts);zh=pred(hc);zs=pred(sc);q=1-z[:,:,0];qh=1-zh[:,:,0];qs=1-zs[:,:,0];fg=torch.from_numpy(d['pixels'][ids].reshape(-1,256)!=0);r=z[:,:,1:].reshape(-1,256,6,3).sum(-1)/(q[:,:,None].clamp_min(1e-8));rh=zh[:,:,1:].reshape(-1,256,6,3).sum(-1)/(qh[:,:,None].clamp_min(1e-8));idx=torch.arange(len(ids))
    orig=r[idx,:,torch.tensor(h)];other=r[idx,:,torch.tensor(hp)];repl=rh[idx,:,torch.tensor(hp)];row[key]=dict(shape_mean_abs_occupancy_shift=float((q-qs).abs().mean()),hue_mean_abs_occupancy_shift=float((q-qh).abs().mean()),requested_hue_probability_on_true_fg=float(orig[fg].mean()),counterfactual_hue_probability_delta_on_true_fg=float((repl-other)[fg].mean()),hue_replacement_increases_probability_fraction=float(((repl-other)[fg]>0).float().mean()))
   results.append(row)
 Path(args.out).write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
