"""PIXEL-004A frozen-checkpoint audit. Requires original PIXEL-003 directory."""
import argparse,sys,hashlib,json,time
from pathlib import Path
import numpy as np,torch

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def panels(data):
    rng=np.random.default_rng(404);a=data['attrs'];s=data['split'];out={}
    for part,k in [(1,1),(2,5)]:
        groups=sorted(set(tuple(x[:2]) for x in a[s==part]));ids=[]
        for shape,hue in groups:
            pool=np.flatnonzero((s==part)&(a[:,0]==shape)&(a[:,1]==hue));ids.extend(rng.choice(pool,k,replace=False).tolist())
        out[str(part)]=np.array(ids,dtype=np.int64)
    return out

def choose(z,mode,gen):
    p=z.softmax(-1);q=p[:,1:].sum(-1);shade=1+p[:,1:].argmax(-1)
    if mode=='joint':return p.argmax(-1)
    if mode=='occupancy':return torch.where(q>0.5,shade,0)
    if mode=='hue':
        h=p[:,1:].reshape(-1,6,3);i=h.sum(-1).argmax(-1);j=h[torch.arange(len(i)),i].argmax(-1);return torch.where(q>0.5,1+3*i+j,0)
    if mode=='sample':return torch.multinomial(p,1,generator=gen).squeeze(-1)
    raise ValueError(mode)

def metrics(a,y,attrs,ids):
    fg=a!=0;truth=y!=0;inter=(fg&truth).sum((1,2));union=(fg|truth).sum((1,2));hue=(((a.astype(np.int64)-1)//3)==attrs[ids,1,None,None])&fg
    f=fg.sum((1,2));good=hue.sum((1,2));iou=inter/np.maximum(union,1);hr=good/np.maximum(f,1)
    return dict(n=len(ids),nonempty=int((f>0).sum()),exact=int((a==y).all((1,2)).sum()),mean_iou=float(iou.mean()),hue_micro=float(good.sum()/max(1,f.sum())),hue_per_image=float(hr.mean()),foreground_fraction=float(fg.mean()),pixel_accuracy=float((a==y).mean()),per_image=[dict(id=int(i),iou=float(j),hue=float(h),pixels=int(n)) for i,j,h,n in zip(ids,iou,hr,f)])

@torch.inference_mode()
def run(m,p,c,attrs,ids,seed):
    y=p[ids];cs=c[ids];n=len(ids);ys=y.reshape(n,256);x=torch.cat((torch.full((n,1),19),ys[:,:-1]),1);q=[];j=[]
    for a,b in zip(x.split(8),cs.split(8)):
        z=m(a,b).softmax(-1);q.append(z[:,:,1:].sum(-1));j.append(z.argmax(-1)!=0)
    q=torch.cat(q);j=torch.cat(j);fg=ys!=0;binary=q>0.5
    diag=dict(true_fg=int(fg.sum()),mean_q_on_fg=float(q[fg].mean()),mean_q_on_bg=float(q[~fg].mean()),binary_fg_recall=float(binary[fg].float().mean()),joint_fg_recall=float(j[fg].float().mean()),binary_accuracy=float((binary==fg).float().mean()),joint_vs_binary_fg_disagreements=int(((binary!=j)&fg).sum()))
    out={};rows={}
    for mode in ['joint','occupancy','hue','sample']:
        gen=torch.Generator().manual_seed(seed+404);cond=m.encode_caption(cs);token=torch.full((n,1),19);state=None;parts=[]
        for _ in range(256):
            z,state=m(token,cond=cond,state=state,carry=True);token=choose(z[:,-1],mode,gen)[:,None];parts.append(token)
        a=torch.cat(parts,1).reshape(n,16,16).numpy();out[mode]=a;rows[mode]=metrics(a,y.numpy(),attrs,ids)
    return diag,rows,dict(ids=ids,target=y.numpy(),**out)

def main():
    a=argparse.ArgumentParser();a.add_argument('--source',required=True);a.add_argument('--out',required=True);a.add_argument('--run',required=True);opt=a.parse_args();source=Path(opt.source).resolve();sys.path.insert(0,str(source));from pixel_v2 import PixelCOG,caption_ids
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(404);start=time.perf_counter()
    data=np.load(source/'procedural.npz');p=torch.from_numpy(data['pixels'].astype(np.int64));caps=json.loads((source/'captions.json').read_text());c=torch.tensor([caption_ids(x,48) for x in caps]);rd=source/'runs'/opt.run;cfg=json.loads((rd/'config.json').read_text());old=json.loads((rd/'metrics.json').read_text());assert sha(rd/'model.pt')==old['checkpoint_sha256'];assert sha(source/'procedural.npz')==cfg['dataset_sha256'];assert sha(source/'captions.json')==cfg['caption_sha256'];m=PixelCOG(cfg['arm'],ff=cfg['ff'],colors=19,variant=cfg['variant']);m.load_state_dict(torch.load(rd/'model.pt',map_location='cpu',weights_only=True));m.eval();assert sum(v.numel() for v in m.parameters())==cfg['params'];out=Path(opt.out)/opt.run;out.mkdir(parents=True,exist_ok=False)
    res=dict(source_run=opt.run,source_sha256=old['checkpoint_sha256'],config=cfg,panel_seed=404,torch=str(torch.__version__))
    for key,ids in panels(data).items():
        diag,rows,raw=run(m,p,c,data['attrs'],ids,cfg['seed']);res[key]=dict(diagnostic=diag,modes=rows);np.savez_compressed(out/f'{key}.npz',**raw)
    res['elapsed_seconds_not_benchmark']=time.perf_counter()-start;(out/'metrics.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');print(opt.run,res['elapsed_seconds_not_benchmark'],flush=True)
if __name__=='__main__':main()
