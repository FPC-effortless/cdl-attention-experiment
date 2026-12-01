"""Non-neural controls over exact training exposure and the same fixed dev panels."""
import numpy as np,json,math
from pathlib import Path
from collections import Counter
x=np.load('procedural.npz');p,a,s=x['pixels'],x['attrs'],x['split'];caps=json.load(open('captions.json'));dr=np.random.default_rng(90210);panels={str(j):dr.permutation(np.flatnonzero(s==j))[:48] for j in (1,2)}
def ngrams(txt):return Counter(' '+txt[i:i+3] for i in range(len(txt)-2))
ng=[ngrams(c) for c in caps]
def score(a,b):return sum((a&b).values())/max(1,sum((a|b).values()))
def metrics(pred,y,attrs):
 f0=y!=0;f1=pred!=0;inter=(f0&f1).sum((1,2));union=(f0|f1).sum((1,2));hue=(((pred.astype(np.int64)-1)//3)==attrs[:,1,None,None])&f1
 return {'mean_iou':float(np.mean(inter/np.maximum(1,union))),'pixel_accuracy':float(np.mean(pred==y)),'foreground_exact':float(np.sum((pred==y)&f0)/f0.sum()),'predicted_foreground_fraction':float(f1.mean()),'target_foreground_fraction':float(f0.mean()),'requested_hue_fraction':float(hue.sum()/max(1,f1.sum())),'nonempty':int(np.any(f1,axis=(1,2)).sum()),'exact_images':int(np.all(pred==y,axis=(1,2)).sum()),'n':len(y)}
res={}
for seed in (1001,1002):
 order=np.random.default_rng(seed+1234).choice(np.flatnonzero(s==0),(96,8),replace=True);pool=np.unique(order);r={'unique_training_images_exposed':len(pool)}
 for k,ids in panels.items():
  ids=ids[:12];y=p[ids];bg=np.zeros_like(y);raw=[max(pool,key=lambda j:(score(ng[i],ng[j]),-int(j))) for i in ids];parsed=[min(pool,key=lambda j:(int(np.sum(a[i]!=a[j])),int(j))) for i in ids];r[k]={'background':metrics(bg,y,a[ids]),'caption_trigram_retrieval':metrics(p[raw],y,a[ids]),'structured_attribute_retrieval':metrics(p[parsed],y,a[ids])};np.savez_compressed(f'controls-{seed}-{k}.npz',ids=ids,background=bg,trigram=p[raw],structured=p[parsed],raw_source_ids=raw,parsed_source_ids=parsed)
 res[str(seed)]=r
Path('controls.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
