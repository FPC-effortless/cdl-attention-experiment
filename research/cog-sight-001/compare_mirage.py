"""Frozen Mirage comparison on the exact VOC validation split. Never trains Mirage."""
import argparse, json, time, os, hashlib, importlib.metadata, platform
from pathlib import Path
os.environ['CACTUS_TELEMETRY']='0'
os.environ.pop('CACTUS_CLOUD_API_KEY',None)
import numpy as np
from PIL import Image
from train import Data, CLASSES, score
# Prospective literal synonyms only; no scoring-time manual relabeling.
ALIASES={c:c for c in CLASSES}
ALIASES.update({'airplane':'aeroplane','plane':'aeroplane','bike':'bicycle','motorcycle':'motorbike','dining table':'diningtable','potted plant':'pottedplant','plant pot':'pottedplant','couch':'sofa','tv':'tvmonitor','television':'tvmonitor','tv monitor':'tvmonitor','man':'person','woman':'person','boy':'person','girl':'person','child':'person','adult':'person','people':'person'})
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('data'));p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    import cactus
    if not a.weights.exists():raise FileNotFoundError(a.weights)
    a.root.mkdir(parents=True,exist_ok=True);a.out.mkdir(parents=True,exist_ok=False)
    Data(a.root,'train',192);v=Data(a.root,'val',192)
    model=cactus.Mirage(weights=str(a.weights))
    h=hashlib.sha256()
    with a.weights.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    meta={'cactus_version':importlib.metadata.version('cactus-compute'),'weights_sha256':h.hexdigest(),'weights_bytes':a.weights.stat().st_size,'hardware':platform.machine(),'val_ids_sha256':hashlib.sha256('\n'.join(Path(x).stem for x in v.ds.images).encode()).hexdigest(),'aliases':ALIASES,'conf':.05,'max_objects':64}
    (a.out/'run.json').write_text(json.dumps(meta,indent=2))
    records=[];times=[];unknown=0;total=0
    for i in range(len(v)):
        _,gt,id=v[i]
        with Image.open(v.ds.images[i]) as im:
            img=im.convert('RGB');t=time.perf_counter();r=model.describe(img,sections=['objects'],fields=['bbox','score'],conf=.05,max_objects=64);ms=(time.perf_counter()-t)*1000
        if isinstance(r,str):r=json.loads(r)
        if not isinstance(r,dict) or not isinstance(r.get('objects'),list):raise ValueError('unexpected Mirage output schema: '+repr(r)[:1000])
        pred=[]
        for ob in r['objects']:
            name=ob['name'].strip().lower();total+=1
            if name not in ALIASES:unknown+=1;continue
            box=np.asarray(ob['bbox'],dtype=float)
            if box.shape!=(4,) or not np.isfinite(box).all() or box.min()<0 or box.max()>1000 or np.any(box[2:]<box[:2]):raise ValueError('invalid Mirage box')
            conf=float(ob['score'])
            if not np.isfinite(conf) or not 0<=conf<=1:raise ValueError('invalid Mirage score')
            pred.append([CLASSES.index(ALIASES[name]),conf,*(box/1000).tolist()])
        rec={'id':id,'gt':gt.tolist(),'pred':pred,'raw':r,'ms':ms};records.append(rec)
        with (a.out/'raw.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
        if i:times.append(ms)
        if (i+1)%50==0:print('images',i+1,flush=True)
    final={'validation':score(records),'images':len(records),'unknown_names':unknown,'returned_objects':total,'median_describe_ms':float(np.median(times)),'latency_samples_ms':times}
    (a.out/'final.json').write_text(json.dumps(final,indent=2));print(json.dumps(final),flush=True)
if __name__=='__main__':main()
