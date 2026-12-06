"""Offline audit of frozen VOC07 best-epoch predictions; no inference or fitting.
NMS .5 is an exploratory validation-only intervention, not an independent test.
"""
import argparse,json,zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
CLASSES='aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor'.split()
def iou(a,b):
    inter=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0).prod(-1)
    return inter/np.maximum(np.maximum(a[:,2:]-a[:,:2],0).prod(-1)[:,None]+np.maximum(b[:,2:]-b[:,:2],0).prod(-1)[None,:]-inter,1e-12)
def nms(p):
    if not len(p):return p
    overlap=iou(p[:,2:],p[:,2:]);keep=[];suppressed=np.zeros(len(p),bool)
    for i in np.argsort(-p[:,1],kind='stable'):
        if suppressed[i]:continue
        keep.append(i);suppressed|=(overlap[i]>.5)&(p[:,0]==p[i,0])
    return p[keep]
def score(gts,preds):
    ap=[];rec=[]
    for c in range(20):
        gs=[g[g[:,0]==c] for g in gts];count=sum((g[:,5]==0).sum() for g in gs);seen=[set() for g in gs]
        assert count>0
        rows=[]
        for i,p in enumerate(preds):
            p=p[p[:,0]==c];g=gs[i]
            if len(p)==0:continue
            if len(g):
                z=iou(p[:,2:],g[:,1:5]);idx=z.argmax(1);mx=z.max(1)
                rows.extend((s,i,int(j),float(v)) for s,j,v in zip(p[:,1],idx,mx))
            else:rows.extend((s,i,-1,0.) for s in p[:,1])
        rows.sort(key=lambda x:-x[0]);tp=[];fp=[]
        for s,i,j,v in rows:
            if j>=0 and v>=.5:
                if gs[i][j,5]:continue
                hit=j not in seen[i];seen[i].add(j);tp.append(int(hit));fp.append(int(not hit))
            else:tp.append(0);fp.append(1)
        t=np.cumsum(tp);f=np.cumsum(fp);r=t/count;p=t/np.maximum(t+f,1)
        ap.append(float(np.mean([p[r>=x].max() if np.any(r>=x) else 0 for x in np.linspace(0,1,11)])))
        rec.append(float(r[-1]) if len(r) else 0.)
    return dict(map=float(np.mean(ap)),recall=float(np.mean(rec)),ap_by_class=dict(zip(CLASSES,ap)))
def audit(path):
    with zipfile.ZipFile(path) as z:
        f=next(n for n in z.namelist() if n.endswith('/final.json'));base=f.rsplit('/',1)[0];meta=json.loads(z.read(f));cfg=json.loads(z.read(base+'/run.json'));rows=json.loads(z.read(base+f'/val-{meta["best_epoch"]:03d}.json'))
    assert len(rows)==2510
    gs=[np.asarray(r['gt'],float).reshape(-1,6) for r in rows];ps=[np.asarray(r['pred'],float).reshape(-1,6) for r in rows]
    hist=np.zeros(20,int);bins=np.zeros((3,2),int);matched=correct=0;total=0;covered=np.zeros(3,int)
    for g,p in zip(gs,ps):
        hist+=np.bincount(p[:,0].astype(int),minlength=20);g=g[g[:,5]==0];total+=len(g)
        if not len(g):continue
        area=(g[:,3:5]-g[:,1:3]).prod(-1);bid=np.digitize(area,[.02,.15]);bins[:,0]+=np.bincount(bid,minlength=3)
        if not len(p):continue
        z=iou(g[:,1:5],p[:,2:]);mx=z.max(1)
        for k,t in enumerate([1,10,64]):covered[k]+=(z[:,:t].max(1)>=.5).sum()
        bins[:,1]+=np.bincount(bid[mx>=.5],minlength=3);gi,pi=linear_sum_assignment(-z);good=z[gi,pi]>=.5;matched+=good.sum();correct+=(good&(g[gi,0]==p[pi,0])).sum()
    raw=score(gs,ps);assert abs(raw['map']-meta['validation']['map50_voc07'])<1e-10,(raw['map'],meta['validation']['map50_voc07'])
    sup=[nms(p) for p in ps];post=score(gs,sup)
    return {'run':base,'seed':cfg['seed'],'params':cfg['params'],'best_epoch':meta['best_epoch'],'n_images':len(rows),'non_difficult':total,'prediction_histogram':dict(zip(CLASSES,hist.tolist())),'person_fraction':float(hist[14]/hist.sum()),'classes_with_nonzero_ap':sum(x>0 for x in raw['ap_by_class'].values()),'coverage_top1_10_64':(covered/total).tolist(),'size_covered':bins.tolist(),'conditional_class_accuracy':float(correct/matched) if matched else None,'raw':raw,'nms50':post,'nms_mean_predictions':float(np.mean([len(p) for p in sup]))}
def main():
    p=argparse.ArgumentParser();p.add_argument('archives',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();result=[]
    for path in a.archives:
        r=audit(path);r['artifact']=path.name;result.append(r);print(json.dumps({k:r[k] for k in ['run','person_fraction','classes_with_nonzero_ap','coverage_top1_10_64','size_covered','conditional_class_accuracy','nms_mean_predictions']}|{'raw_map':r['raw']['map'],'nms_map':r['nms50']['map']}),flush=True)
    a.out.write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
