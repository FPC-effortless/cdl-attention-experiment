"""Frozen checkpoint causal workspace diagnostic, real VOC validation only.
No retraining or target-conditioned routing. Ground truth used only by scorer."""
import argparse,json,math,types
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from model import Sight
from train import Data,collate,score

def run(m,loader,device,mode,seed,out):
    m.eval();records=[];stats=[];rng=torch.Generator(device=device).manual_seed(seed)
    hooks=[]
    for k,unit in enumerate(m.units):
        def hook(mod,args,output,k=k):
            x,h,w=args
            b,n,d=x.shape
            x=x+mod.local(x.transpose(1,2).reshape(b,d,h,w)).flatten(2).transpose(1,2)
            u=mod.norm(x);p=mod.key(u).softmax(-1)
            a=p*mod.write(u).sigmoid() if mod.mode=='relational' else p
            mass=a.sum(1);v=mod.value(u);state=a.transpose(1,2)@v/(mass[...,None]+1.)
            q=mod.query(u).softmax(-1)
            occ=mass/mass.sum(-1,keepdim=True).clamp_min(1e-12)
            stats.append({'unit':k,'images':b,'effective_slots_mean':float((-(occ*occ.clamp_min(1e-12).log()).sum(-1)).exp().mean()),'write_entropy_mean':float((-(p*p.clamp_min(1e-12).log()).sum(-1)).mean()),'read_entropy_mean':float((-(q*q.clamp_min(1e-12).log()).sum(-1)).mean()),'mean_admission':float(a.sum(-1).mean()),'max_slot_mass_fraction':float(occ.max(-1).values.mean())})
            if mode=='zero':state=torch.zeros_like(state)
            elif mode=='permute':state=state[:,torch.randperm(state.shape[1],generator=rng,device=device)]
            elif mode=='mean':state=state.mean(1,keepdim=True).expand_as(state)
            elif mode=='cross_image':
                if b<2:raise RuntimeError('cross-image diagnostic requires paired batches')
                state=state.roll(1,0)
            msg=mod.out(q@state)*mod.read(u).sigmoid()
            z=x+msg
            result=z+mod.mix(z)
            if mode=='native':
                torch.testing.assert_close(result,output[0],rtol=1e-5,atol=1e-6)
                return output
            return result,state
        hooks.append(unit.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            for x,t,ids in loader:
                l,b=m(x.to(device));s,c=l.softmax(-1)[...,:20].max(-1)
                for i,id in enumerate(ids):
                    top=s[i].argsort(descending=True)[:64]
                    pred=torch.cat([c[i,top,None],s[i,top,None],b[i,top]],-1).cpu().tolist()
                    records.append({'id':id,'gt':t[i].tolist(),'pred':pred})
    finally:
        for h in hooks:h.remove()
    out.write_text(json.dumps(records))
    keys=[k for k in stats[0] if k not in ('unit','images')]
    by_unit={}
    for i in range(len(m.units)):
        rows=[r for r in stats if r['unit']==i];total=sum(r['images'] for r in rows)
        by_unit[i]={k:sum(r[k]*r['images'] for r in rows)/total for k in keys}
    return {'metrics':score(records),'slot_statistics':by_unit,'images':len(records)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--root',type=Path,default=Path('data'));p.add_argument('--out',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],required=True);p.add_argument('--seed',type=int,default=1009);a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(2);device=torch.device(a.device)
    # Only trusted original own-research checkpoints, no arbitrary external pickle.
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    cfg=ck['config']
    if cfg['mode'] not in ('relational','ungated'):raise ValueError('workspace model required')
    m=Sight(cfg['mode']).to(device);m.load_state_dict(ck['model'],strict=True)
    a.root.mkdir(parents=True,exist_ok=True);a.out.mkdir(parents=True,exist_ok=False)
    Data(a.root,'train',cfg['size']);v=Data(a.root,'val',cfg['size'])
    assert len(v)==2510
    loader=DataLoader(v,batch_size=10,collate_fn=collate,shuffle=False,num_workers=0)
    import hashlib
    ids=hashlib.sha256('\n'.join(Path(x).stem for x in v.ds.images).encode()).hexdigest()
    if ids!=cfg['val_ids_sha256']:raise ValueError('validation identity mismatch')
    results={}
    for mode in ('native','zero','permute','mean','cross_image'):
        results[mode]=run(m,loader,device,mode,a.seed,a.out/(mode+'.json'))
        print(mode,json.dumps(results[mode]),flush=True)
    base=results['native']['metrics']['map50_voc07']
    result={'checkpoint_epoch':ck['epoch'],'config':cfg,'seed':a.seed,'conditions':results,'delta_map50':{k:v['metrics']['map50_voc07']-base for k,v in results.items()}}
    (a.out/'diagnostics.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
