"""Frozen proposal coverage and ranking audit; no optimization or target-conditioned inputs."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou
from pyramid import PyramidSight
from train import Data,collate,score

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--scale',choices=['coarse','pyramid'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,default=Path('data'));a=p.parse_args()
    torch.set_num_threads(2)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False);cfg=ck['config']
    m=PyramidSight(cfg['mode'],a.scale);m.load_state_dict(ck['model'],strict=True);m.eval()
    Data(a.root,'train',cfg['size']);ds=Data(a.root,'val',cfg['size']);assert len(ds)==2510
    import hashlib
    assert hashlib.sha256('\n'.join(Path(x).stem for x in ds.ds.images).encode()).hexdigest()==cfg['val_ids_sha256']
    loader=DataLoader(ds,batch_size=10,collate_fn=collate,shuffle=False)
    limits=[1,10,64,144,720];coverage={k:[0,0,0] for k in limits};class_cov={k:0 for k in limits};totals=np.zeros(3,dtype=int);replay=[];sizes={'coarse':[],'fine':[]};wins={'coarse':0,'fine':0};gt_total=0
    for x,t,ids in loader:
        l,b=m(x);s,c=(l[...,:20].softmax(-1)*(-l[...,20:]).sigmoid()).max(-1)
        for i,id in enumerate(ids):
            order=s[i].argsort(descending=True);top=order[:64]
            pred=torch.cat([c[i,top,None],s[i,top,None],b[i,top]],-1).tolist()
            replay.append({'id':id,'gt':t[i].tolist(),'pred':pred})
            g=t[i][t[i][:,5]==0];box=b[i];area=(box[:,2:]-box[:,:2]).clamp_min(0).prod(-1)
            sizes['coarse'].extend(area[:144].tolist());sizes['fine'].extend(area[144:].tolist())
            if not len(g):continue
            gt_total+=len(g);ga=(g[:,3:5]-g[:,1:3]).prod(-1);bins=torch.bucketize(ga,torch.tensor([.02,.15]),right=True)
            totals+=np.bincount(bins.numpy(),minlength=3)
            z=box_iou(g[:,1:5],box);correct=g[:,0,None].long()==c[i][None,:]
            mx,ix=z.max(1)
            wins['coarse']+=int(((mx>=.5)&(ix<144)).sum());wins['fine']+=int(((mx>=.5)&(ix>=144)).sum())
            for k in limits:
                rank=order[:k];v=z[:,rank];hit=v.max(1).values>=.5
                for bin in range(3):coverage[k][bin]+=int((hit&(bins==bin)).sum())
                class_cov[k]+=int(((v>=.5)&correct[:,rank]).any(1).sum())
    result={'scale':a.scale,'config':cfg,'checkpoint_epoch':ck['epoch'],'gt_size_counts':totals.tolist(),'coverage_by_budget_and_size':{k:(np.array(v)/totals).tolist() for k,v in coverage.items()},'coverage_total':{k:sum(v)/gt_total for k,v in coverage.items()},'correct_class_coverage':{k:v/gt_total for k,v in class_cov.items()},'best_iou_hit_level':wins,'predicted_area_quantiles':{k:np.quantile(v,[.05,.25,.5,.75,.95]).tolist() for k,v in sizes.items() if v},'native_top64_replay':score(replay)}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
