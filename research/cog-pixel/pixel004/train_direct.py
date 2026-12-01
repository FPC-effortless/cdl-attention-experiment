"""PIXEL-004B: direct coordinate-conditioned canvas model, unchanged source operators."""
import argparse,sys,json,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from decode_audit import sha,panels,choose,metrics

def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
@torch.inference_mode()
def evaluate(m,p,c,attrs,ids,seed,out,key):
    m.eval();y=p[ids];cs=c[ids];n=len(ids);ys=y.reshape(n,256);z=torch.cat([m(torch.full((len(cc),256),19),cc) for cc in cs.split(8)]);loss=F.cross_entropy(z.flatten(0,1),ys.flatten(),reduction='none').reshape_as(ys);fg=ys!=0
    scores={};raw=dict(ids=ids,target=y.numpy()); flat=z.reshape(-1,19)
    for mode in ('joint','occupancy','hue','sample'):
        gen=torch.Generator().manual_seed(seed+404);a=choose(flat,mode,gen).reshape(n,16,16).numpy();raw[mode]=a;scores[mode]=metrics(a,y.numpy(),attrs,ids)
    np.savez_compressed(out/f'{key}.npz',**raw)
    return dict(marginal_bpp=float(loss.mean()/np.log(2)),foreground_marginal_bpp=float(loss[fg].mean()/np.log(2)),modes=scores)

def main():
    a=argparse.ArgumentParser();a.add_argument('--source',required=True);a.add_argument('--arm',required=True);a.add_argument('--seed',type=int,required=True);a.add_argument('--out',required=True);args=a.parse_args();source=Path(args.source).resolve();sys.path.insert(0,str(source));from pixel_v2 import match_parameters,caption_ids
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(args.seed);np.random.seed(args.seed);steps=192;batch=8
    out=Path(args.out)/f'{args.arm}-{args.seed}';out.mkdir(parents=True,exist_ok=False);data=np.load(source/'procedural.npz');p=torch.from_numpy(data['pixels'].astype(np.int64));caps=json.loads((source/'captions.json').read_text());c=torch.tensor([caption_ids(x,48) for x in caps]);train=np.flatnonzero(data['split']==0);order=np.random.default_rng(args.seed+1234).choice(train,(steps,batch),replace=True);old=source/'runs'/f'{args.arm}-mean_factor-{args.seed}';assert np.array_equal(order[:96],np.load(old/'order.npy'));cfg=json.loads((old/'config.json').read_text());assert sha(source/'procedural.npz')==cfg['dataset_sha256'];assert sha(source/'captions.json')==cfg['caption_sha256'];np.save(out/'order.npy',order)
    m,ff,n=match_parameters(args.arm,colors=19,variant='mean_factor');assert n==cfg['params'] and ff==cfg['ff'];o=torch.optim.AdamW(m.parameters(),lr=.0005,weight_decay=.01);start=time.perf_counter();log=[];x=torch.full((batch,256),19);panel=panels(data);dump(out/'config.json',dict(arm=args.arm,seed=args.seed,params=n,ff=ff,steps=steps,batch=batch,order_sha256=sha(out/'order.npy'),historical_first96_match=True,dataset_sha256=cfg['dataset_sha256'],caption_sha256=cfg['caption_sha256'],source_sha256=sha(source/'pixel_v2.py'),operator_sha256=sha(source/'repair009.py'),torch=str(torch.__version__),objective='categorical NLL, all-BOS fixed canvas input',optimizer='AdamW lr .0005 warmup 8 clip 1 wd .01',panels={k:v.tolist() for k,v in panel.items()}))
    for j,idx in enumerate(order,1):
        m.train();y=p[idx].reshape(batch,256);o.zero_grad(set_to_none=True);o.param_groups[0]['lr']=.0005*min(1,j/8);z=m(x,c[idx]);loss=F.cross_entropy(z.flatten(0,1),y.flatten());loss.backward();g=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);o.step()
        if j==1 or j%16==0:
            row=dict(step=j,loss=loss.item(),grad=g.item(),elapsed_seconds_not_benchmark=time.perf_counter()-start);log.append(row);dump(out/'train.json',log);print(args.arm,args.seed,row,flush=True)
        if j in (96,192):
            snap=out/str(j);snap.mkdir();torch.save(m.state_dict(),snap/'model.pt');res=dict(step=j,exposure=j*batch*256,checkpoint_sha256=sha(snap/'model.pt'))
            for k,ids in panel.items():res[k]=evaluate(m,p,c,data['attrs'],ids,args.seed,snap,k)
            dump(snap/'metrics.json',res)
    print('DONE',args.arm,args.seed,flush=True)
if __name__=='__main__':main()
