"""Full CUDA-only real WikiText-103 campaign. No synthetic fallback."""
import argparse, hashlib, json, math, os, random, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from model import NativeLM
from fusion import FusedHH,GeoBus

MODES=('native','matched','local','cross','centroid','geo','transformer')
def count(m): return sum(p.numel() for p in m.parameters())
def build(mode,block=32, strength=.5):
    if mode=='native': return NativeLM('HH')
    if mode=='matched': return NativeLM('HH',ff=(1599,1600))
    if mode=='transformer': return NativeLM('A0',ff=(1704,1705))
    return FusedHH(NativeLM('HH'),GeoBus(mode=mode,block=block,strength=strength))

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()

def prepare(root):
    from datasets import load_dataset
    root.mkdir(parents=True,exist_ok=True)
    ds=load_dataset('Salesforce/wikitext','wikitext-103-raw-v1')
    manifest={'dataset':'Salesforce/wikitext','config':'wikitext-103-raw-v1','encoding':'UTF-8 each row followed by newline','splits':{}}
    for split in ('train','validation','test'):
        p=root/(split+'.bin');tmp=p.with_suffix('.tmp')
        with tmp.open('wb') as f:
            for row in ds[split]: f.write(row['text'].encode('utf-8')+b'\n')
        tmp.replace(p);manifest['splits'][split]={'bytes':p.stat().st_size,'sha256':sha(p),'fingerprint':ds[split]._fingerprint}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2))

def open_data(root):
    manifest=json.loads((root/'manifest.json').read_text());arrays={}
    for split,info in manifest['splits'].items():
        p=root/(split+'.bin');assert p.stat().st_size==info['bytes'] and sha(p)==info['sha256'],f'Corrupted dataset {split}'
        arrays[split]=np.memmap(p,dtype=np.uint8,mode='r')
    return arrays,manifest

def windows(data, starts, length, device):
    return torch.from_numpy(np.stack([data[i:i+length+1] for i in starts]).astype(np.int64)).to(device)

def evaluate(model,data,device,seq=1024,batch=8,limit=0,carry=True):
    model.eval();total=0.;n=0
    # Each contiguous shard is evaluated once; no history shared across shards.
    size=len(data) if not limit else min(limit,len(data));stride=(size-1)//batch
    if stride<1: raise ValueError('empty eval')
    offsets=np.arange(batch)*stride;state=None
    with torch.inference_mode():
        for t in range(0,stride,seq):
            length=min(seq,stride-t);x=windows(data,offsets+t,length,device)
            y,state=model(x[:,:-1],state if carry else None,carry=True);total+=F.cross_entropy(y.flatten(0,1),x[:,1:].flatten(),reduction='sum').item();n+=batch*length
            # Transformer cache grows with shard length: default final comparison uses fixed windows for every model.
    model.train();return {'bpb':total/n/math.log(2),'targets':n,'carry':carry}

def save_atomic(obj,p):
    tmp=p.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(p)

def run(args):
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required; refusing a CPU substitute')
    device=torch.device('cuda');torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=args.tf32;torch.backends.cudnn.allow_tf32=args.tf32
    data,manifest=open_data(args.data); m=build(args.mode,args.block,args.strength).to(device); opt=torch.optim.AdamW(m.parameters(),lr=args.lr,betas=(.9,.95),weight_decay=.1)
    # Independent sampler RNG ensures matched training examples across models.
    rng=np.random.default_rng(args.seed+100000);args.out.mkdir(parents=True,exist_ok=True);ck=args.out/'latest.pt';log=args.out/'metrics.jsonl';start=0;elapsed=0.; best=float('inf')
    config={k:(str(v) if isinstance(v,Path) else v) for k,v in vars(args).items() if k not in ('resume',)}
    meta={'config':config,'parameters':count(m),'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'cuda':torch.version.cuda,'data':manifest,'precision':'FP32'+(' TF32 matmul' if args.tf32 else '')}
    if ck.exists():
        if not args.resume: raise RuntimeError('existing checkpoint; use --resume or a new output folder')
        s=torch.load(ck,map_location='cpu',weights_only=False);assert s['meta']['config']==config and s['meta']['data']==manifest
        m.load_state_dict(s['model']);opt.load_state_dict(s['optimizer']);rng.bit_generator.state=s['sampler'];torch.set_rng_state(s['torch_rng']);torch.cuda.set_rng_state_all(s['cuda_rng']);start=s['step'];elapsed=s['elapsed'];best=s['best']
    (args.out/'run.json').write_text(json.dumps(meta,indent=2));m.train();torch.cuda.synchronize();begin=time.perf_counter();last=begin
    for step in range(start,args.steps):
        starts=rng.integers(0,len(data['train'])-args.seq,size=args.batch);x=windows(data['train'],starts,args.seq,device)
        warm=min(1.,(step+1)/args.warmup); decay=.1+.9*(1+math.cos(math.pi*step/args.steps))/2
        for group in opt.param_groups:group['lr']=args.lr*warm*decay
        opt.zero_grad(set_to_none=True);y=m(x[:,:-1]);loss=F.cross_entropy(y.flatten(0,1),x[:,1:].flatten());loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if (step+1)%args.log_every==0 or step==0:
            torch.cuda.synchronize();now=time.perf_counter();record={'step':step+1,'targets':(step+1)*args.batch*args.seq,'train_bpb':loss.item()/math.log(2),'grad_norm':float(norm),'wall_s':elapsed+now-begin,'peak_gpu_bytes':torch.cuda.max_memory_allocated()};print(json.dumps(record),flush=True)
            with log.open('a') as f:f.write(json.dumps(record)+'\n')
        if (step+1)%args.eval_every==0 or step+1==args.steps:
            val=evaluate(m,data['validation'],device,args.seq,args.eval_batch,args.eval_limit,carry=False);record={'step':step+1,'validation':val};print(json.dumps(record),flush=True)
            with log.open('a') as f:f.write(json.dumps(record)+'\n')
            improved=val['bpb']<best;best=min(best,val['bpb']);torch.cuda.synchronize()
            checkpoint={'meta':meta,'step':step+1,'model':m.state_dict(),'optimizer':opt.state_dict(),'sampler':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'elapsed':elapsed+time.perf_counter()-begin,'best':best}
            save_atomic(checkpoint,ck)
            if improved:save_atomic(checkpoint,args.out/'best.pt')
    # Held-out test is separate, not used for model selection. Same fixed window for all modes.
    s=torch.load(args.out/'best.pt',map_location='cpu',weights_only=False);m.load_state_dict(s['model']);result={'selected_step':s['step'],'validation_best':s['best'],'test':evaluate(m,data['test'],device,args.seq,args.eval_batch,0,carry=False),'targets_presented':args.steps*args.batch*args.seq}
    (args.out/'final.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('wikitext103'));p.add_argument('--prepare',action='store_true');p.add_argument('--mode',choices=MODES,default='geo');p.add_argument('--seed',type=int,default=17);p.add_argument('--out',type=Path,default=Path('runs/geo-17'));p.add_argument('--block',type=int,default=32);p.add_argument('--strength',type=float,default=.5);p.add_argument('--seq',type=int,default=1024);p.add_argument('--batch',type=int,default=4);p.add_argument('--steps',type=int,default=24576);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--warmup',type=int,default=512);p.add_argument('--eval-every',type=int,default=1024);p.add_argument('--eval-limit',type=int,default=1048576);p.add_argument('--eval-batch',type=int,default=8);p.add_argument('--log-every',type=int,default=64);p.add_argument('--resume',action='store_true');p.add_argument('--tf32',action='store_true');a=p.parse_args()
    if a.prepare:prepare(a.data);return
    if a.mode in ('local','cross','centroid','geo') and a.seq<2*a.block: p.error('need at least two commit blocks per training window')
    run(a)
if __name__=='__main__':main()
