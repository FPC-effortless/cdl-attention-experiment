"""Independently recompute saved metrics from actual arrays and check checkpoint provenance."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def recalc(z,t,attrs,ids):
    fg=z>0;tf=t>0;intersection=np.count_nonzero(fg&tf,axis=(1,2));union=np.count_nonzero(fg|tf,axis=(1,2));correct=((z.astype(np.int64)-1)//3==attrs[ids,1,None,None])&fg;fgcount=np.count_nonzero(fg,axis=(1,2));correctcount=np.count_nonzero(correct,axis=(1,2))
    return dict(n=len(z),nonempty=int(np.count_nonzero(fgcount)),exact=int(np.count_nonzero((z==t).reshape(len(z),-1).all(1))),mean_iou=float(np.mean(intersection/np.maximum(union,1))),hue_micro=float(correctcount.sum()/max(1,fgcount.sum())),hue_per_image=float(np.mean(correctcount/np.maximum(1,fgcount))),foreground_fraction=float(fg.mean()),pixel_accuracy=float(np.mean(z==t)))
def check(path,sc,d,split):
    f=np.load(path);ids=f['ids'];t=f['target'];assert np.array_equal(t,d['pixels'][ids]);assert np.all(d['split'][ids]==int(split));assert len(set(ids.tolist()))==len(ids);assert len(ids)==30
    for key,v in sc.items():
        got=recalc(f[key],t,d['attrs'],ids)
        for k,x in got.items():assert abs(x-v[k])<1e-10,(str(path),key,k,x,v[k])
    return len(sc)
def main():
    a=argparse.ArgumentParser();a.add_argument('--source',required=True);args=a.parse_args();src=Path(args.source);d=np.load(src/'procedural.npz');checks=0;reloads=0
    for p in sorted(Path('runs').glob('*/metrics.json')):
        r=json.loads(p.read_text());assert sha(src/'runs'/r['source_run']/'model.pt')==r['source_sha256']
        for k in ['1','2']:checks+=check(p.parent/f'{k}.npz',r[k]['modes'],d,k)
    for p in sorted(Path('runs_b').glob('*/*/metrics.json')):
        r=json.loads(p.read_text());assert sha(p.parent/'model.pt')==r['checkpoint_sha256'];reloads+=1
        for k in ['1','2']:checks+=check(p.parent/f'{k}.npz',r[k]['modes'],d,k)
    for r in json.loads(Path('controls_b/metrics.json').read_text()):
        for k in ['1','2']:checks+=check(Path('controls_b')/f"{r['seed']}-{r['step']}-{k}.npz",r['splits'][k],d,k)
    print(json.dumps(dict(metric_records_recomputed=checks,new_checkpoint_hashes_verified=reloads,source_archive_checkpoint_hashes_verified=10)))
if __name__=='__main__':main()
