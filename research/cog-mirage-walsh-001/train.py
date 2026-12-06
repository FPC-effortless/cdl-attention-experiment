"""Native HH mixer ablation, real WikiText-103 only; no synthetic fallback."""
import argparse, hashlib, json, math, os, platform, time, subprocess
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cog-geo-fusion'/'cog_geo_fusion_002'))
from model import NativeLM, D

MODES=('native','walsh','band','dense_small','transformer')
def walsh(x):
    n=x.shape[-1]; q=n.bit_length()-1
    if n!=1<<q: raise ValueError('power of two required')
    for i in range(q):
        a,b=x.reshape(*x.shape[:-1],-1,2,1<<i).unbind(-2)
        x=torch.stack((a+b,a-b),-2).flatten(-3)
    perm=[int(format(j^(j>>1),f'0{q}b')[::-1],2) for j in range(n)]
    return x[...,perm]/math.sqrt(n)

class Band(nn.Module):
    def __init__(self,d,k):
        super().__init__();self.k=k;self.w=nn.Parameter(torch.empty(d,k))
        nn.init.normal_(self.w,std=k**-.5)
    def forward(self,x):
        return (F.pad(x,(self.k//2,self.k//2)).unfold(-1,self.k,1)*self.w).sum(-1)

class BandedGLU(nn.Module):
    def __init__(self,d,k,transformed):
        super().__init__();self.g=Band(d,k);self.v=Band(d,k);self.o=Band(d,k)
        self.bias=nn.Parameter(torch.zeros(d));self.transformed=transformed
    def forward(self,x):
        u=walsh(x) if self.transformed else x
        y=self.o(F.gelu(self.g(u)+self.bias,approximate='tanh')*self.v(u))
        return walsh(y) if self.transformed else y

class DenseSmall(nn.Module):
    def __init__(self,d,k):
        super().__init__();self.g=nn.Linear(d,k);self.v=nn.Linear(d,k,bias=False);self.o=nn.Linear(k,d,bias=False)
    def forward(self,x):return self.o(F.gelu(self.g(x),approximate='tanh')*self.v(x))

def build(mode,k):
    m=NativeLM('A0' if mode=='transformer' else 'HH')
    if mode in ('walsh','band','dense_small'):
        for l in m.core.blocks:
            l.ff=DenseSmall(D,k) if mode=='dense_small' else BandedGLU(D,k,mode=='walsh')
    return m

def count(m):return sum(p.numel() for p in m.parameters())
def checks():
    x=torch.randn(3,7,D,dtype=torch.float64)
    w=torch.tensor([[(-1)**((int(format(j^(j>>1),'07b')[::-1],2)&i).bit_count())/math.sqrt(D) for i in range(D)] for j in range(D)],dtype=x.dtype)
    torch.testing.assert_close(walsh(x),x@w.T)
    torch.testing.assert_close(walsh(walsh(x)),x)
    b=Band(D,17).double()
    mat=torch.zeros(D,D,dtype=x.dtype)
    for j in range(D):
        for t in range(17):
            if 0<=j+t-8<D:mat[j,j+t-8]=b.w[j,t]
    torch.testing.assert_close(b(x),x@mat.T)
    print('operator checks passed',flush=True)

def sha(a):return hashlib.sha256(a).hexdigest()
def data(revision):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    rev=revision or HfApi().dataset_info('Salesforce/wikitext').sha
    ds=load_dataset('Salesforce/wikitext','wikitext-103-raw-v1',revision=rev)
    out={};meta={'dataset':'Salesforce/wikitext','config':'wikitext-103-raw-v1','revision':rev,'encoding':'UTF-8 row + newline; continuous split stream','splits':{}}
    for s in ('train','validation','test'):
        raw=b''.join((t+'\n').encode('utf-8') for t in ds[s]['text'])
        out[s]=np.frombuffer(raw,dtype=np.uint8);meta['splits'][s]={'bytes':len(raw),'sha256':sha(raw)}
    return out,meta
def windows(a,starts,seq,device):
    return torch.from_numpy(np.stack([a[i:i+seq+1] for i in starts]).astype(np.int64)).to(device)
def sync(device):
    if device.type=='cuda':torch.cuda.synchronize()
@torch.inference_mode()
def evaluate(m,a,seq,batch,dev):
    m.eval();total=0.;n=0;starts=list(range(0,len(a)-seq,seq))
    for j in range(0,len(starts),batch):
        x=windows(a,starts[j:j+batch],seq,dev);y=m(x[:,:-1]);total+=F.cross_entropy(y.flatten(0,1),x[:,1:].flatten(),reduction='sum').item();n+=x.numel()-len(x)
    i=len(starts)*seq
    if i<len(a)-1:
        x=torch.from_numpy(a[i:].astype(np.int64)).to(dev)[None];y=m(x[:,:-1]);total+=F.cross_entropy(y.flatten(0,1),x[:,1:].flatten(),reduction='sum').item();n+=x.size(1)-1
    assert n==len(a)-1
    return {'bpb':total/n/math.log(2),'targets':n}

def state_bytes(s):
    if torch.is_tensor(s):return s.numel()*s.element_size()
    if isinstance(s,(tuple,list)):return sum(map(state_bytes,s))
    return 0
@torch.inference_mode()
def latency(m,a,dev):
    m.eval();out=[]
    for length in (128,512,1024):
        x=torch.from_numpy(a[:length+32].astype(np.int64)).to(dev)[None];times=[];decode=[]
        for rep in range(6):
            sync(dev);t=time.perf_counter();_,state=m(x[:,:length],carry=True);sync(dev);p=time.perf_counter()-t
            sb=state_bytes(state);sync(dev);t=time.perf_counter()
            for i in range(length,length+32):_,state=m(x[:,i:i+1],state,carry=True)
            sync(dev);d=(time.perf_counter()-t)/32
            if rep:times.append(p);decode.append(d)
        out.append({'context':length,'prefill_ms_samples':[1000*z for z in times],'decode_ms_per_token_samples':[1000*z for z in decode],'prefill_ms_median':1000*float(np.median(times)),'decode_ms_per_token_median':1000*float(np.median(decode)),'state_bytes':sb})
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=MODES,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--device',choices=['cpu','cuda'],required=True);p.add_argument('--steps',type=int,default=24576);p.add_argument('--seq',type=int,default=1024);p.add_argument('--batch',type=int,default=4);p.add_argument('--band',type=int,default=17);p.add_argument('--eval-every',type=int,default=1024);p.add_argument('--threads',type=int,default=2);p.add_argument('--revision');p.add_argument('--out',type=Path,required=True);p.add_argument('--test',action='store_true',help='only after development decisions are locked');a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
    if a.band%2!=1 or not 1<=a.band<=D:raise ValueError('odd band required')
    if a.steps<1 or a.eval_every<1:raise ValueError('positive steps/eval interval required')
    torch.set_num_threads(a.threads);checks();dev=torch.device(a.device);arr,meta=data(a.revision)
    torch.manual_seed(a.seed);m=build(a.mode,a.band).to(dev);rng=np.random.default_rng(a.seed+100000)
    opt=torch.optim.AdamW(m.parameters(),lr=3e-4,betas=(.9,.95),weight_decay=.1)
    a.out.mkdir(parents=True,exist_ok=False)
    run={'config':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'dataset':meta,'torch':torch.__version__,'hardware':torch.cuda.get_device_name() if dev.type=='cuda' else platform.processor() or platform.machine(),'git':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'params':count(m),'mixer_params':sum(count(l.ff) for l in m.core.blocks)}
    (a.out/'run.json').write_text(json.dumps(run,indent=2));best=float('inf');train_s=0.;digest=hashlib.sha256()
    for step in range(1,a.steps+1):
        m.train();sync(dev);t=time.perf_counter()
        starts=rng.integers(0,len(arr['train'])-a.seq,size=a.batch,dtype=np.int64);digest.update(starts.astype('<i8').tobytes());x=windows(arr['train'],starts,a.seq,dev)
        rate=3e-4*min(1,step/min(512,max(1,a.steps//10)))*(.1+.9*(1+math.cos(math.pi*(step-1)/a.steps))/2)
        for g in opt.param_groups:g['lr']=rate
        opt.zero_grad(set_to_none=True);y=m(x[:,:-1]);loss=F.cross_entropy(y.flatten(0,1),x[:,1:].flatten());loss.backward();gn=torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();sync(dev);train_s+=time.perf_counter()-t
        if step%64==0 or step==1 or step==a.steps:
            r={'step':step,'targets':step*a.batch*a.seq,'train_bpb':loss.item()/math.log(2),'train_s':train_s,'grad_norm':float(gn)}
            print(json.dumps(r),flush=True)
            with (a.out/'metrics.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
        if step%a.eval_every==0 or step==a.steps:
            val=evaluate(m,arr['validation'],a.seq,a.batch,dev);r={'step':step,'validation':val,'train_s':train_s}
            print(json.dumps(r),flush=True)
            with (a.out/'metrics.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
            improved=val['bpb']<best;best=min(best,val['bpb'])
            ck={'step':step,'model':m.state_dict(),'optimizer':opt.state_dict(),'sampler':rng.bit_generator.state,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if dev.type=='cuda' else [],'run':run,'best':best}
            torch.save(ck,a.out/'latest.pt')
            if improved:torch.save(ck,a.out/'best.pt')
    ck=torch.load(a.out/'best.pt',map_location='cpu',weights_only=False);m.load_state_dict(ck['model'])
    final={'mode':a.mode,'seed':a.seed,'targets':a.steps*a.seq*a.batch,'sample_sha256':digest.hexdigest(),'training_s':train_s,'training_targets_per_s':a.steps*a.seq*a.batch/train_s,'best_step':ck['step'],'validation_bpb':best,'latency':latency(m,arr['validation'],dev),'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated() if dev.type=='cuda' else None}
    if a.test:final['test']=evaluate(m,arr['test'],a.seq,a.batch,dev)
    (a.out/'final.json').write_text(json.dumps(final,indent=2));print(json.dumps(final),flush=True)
if __name__=='__main__':main()
