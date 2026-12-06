"""Class-agnostic localization and conditional classification from original predictions.
Diagnostic only: oracle association used exclusively in offline metric, never model input."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
def iou(a,b):
    inter=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0).prod(-1)
    return inter/np.maximum(np.maximum(a[:,2:]-a[:,:2],0).prod(-1)[:,None]+np.maximum(b[:,2:]-b[:,:2],0).prod(-1)[None,:]-inter,1e-12)
def main():
    p=argparse.ArgumentParser();p.add_argument('--pred',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    f=json.loads(a.pred.read_text());data=json.loads((a.pred.parent/f"val-{f['best_epoch']:03d}.json").read_text())
    alln=0;covered={k:0 for k in (1,10,64)};correct=matched=0;maxiou=[];by_size={s:[0,0] for s in ('small','medium','large')}
    for r in data:
        g=np.asarray([x for x in r['gt'] if x[5]==0],float).reshape(-1,6);pr=np.asarray(r['pred'],float).reshape(-1,6)
        if not len(g):continue
        pr=pr[np.argsort(-pr[:,1],kind='stable')];alln+=len(g)
        if not len(pr):continue
        z=iou(g[:,1:5],pr[:,2:6]);mx=z.max(1);maxiou.extend(mx.tolist())
        for k in covered:covered[k]+=int((z[:,:k].max(1)>=.5).sum())
        gi,pi=linear_sum_assignment(-z)
        ok=z[gi,pi]>=.5;matched+=int(ok.sum());correct+=int((ok&(g[gi,0]==pr[pi,0])).sum())
        area=(g[:,3:5]-g[:,1:3]).prod(-1)
        for name,mask in [('small',area<.02),('medium',(area>=.02)&(area<.15)),('large',area>=.15)]:
            by_size[name][0]+=int(mask.sum());by_size[name][1]+=int((mask&(mx>=.5)).sum())
    result={'images':len(data),'non_difficult_objects':alln,'oracle_class_agnostic_coverage_at_iou50':{k:v/alln for k,v in covered.items()},'mean_max_iou':float(np.mean(maxiou)),'one_to_one_localized':matched,'correct_class_given_localized':correct/matched if matched else None,'size_bins_gt_and_covered':by_size}
    a.out.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
