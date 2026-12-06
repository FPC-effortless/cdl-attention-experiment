"""Prospective matched real-text experiment. Requires CUDA; never falls back to CPU.
Data: disjoint document manifests, JSONL rows {"id":..., "text":...}.
Token-matched local/cross primary comparison. Native is an unmatched-size reference.
No external reader or supervised addresses. All models predict next bytes.
"""
import argparse, hashlib, json, math, random, time
from pathlib import Path
import torch
import torch.nn.functional as F
from native_hh import NativeLM
from fabric import CrossLayer

def load(path):
    raw=Path(path).read_bytes(); rows=[]; ids=set(); hashes=set()
    for line in raw.splitlines():
        if not line.strip(): continue
        d=json.loads(line); ident=str(d['id']); data=d['text'].encode('utf-8'); h=hashlib.sha256(data).hexdigest()
        if ident in ids or h in hashes: raise ValueError('duplicate ID or text within '+str(path))
        ids.add(ident);hashes.add(h);rows.append(data)
    return rows,ids,hashes,hashlib.sha256(raw).hexdigest()

def train_batch(docs,rng,batch,length,device):
    samples=[]
    for _ in range(batch):
        doc=rng.choice(docs);start=rng.randrange(len(doc)-length)
        samples.append(list(doc[start:start+length+1]))
    x=torch.tensor(samples,dtype=torch.long,device=device)
    return x[:,:-1],x[:,1:]

@torch.no_grad()
def evaluate(model,docs,length,device):
    model.eval();loss=0.;n=0
    for doc in docs:
        if len(doc)<2:continue
        state=None
        for start in range(0,len(doc)-1,length):
            data=torch.tensor(list(doc[start:start+length+1]),dtype=torch.long,device=device)[None]
            z,state=model(data[:,:-1],state=state,carry=True)
            loss+=F.cross_entropy(z.flatten(0,1).float(),data[:,1:].flatten(),reduction='sum').item();n+=data.shape[1]-1
    return {'bpb':loss/n/math.log(2),'targets':n}

def main():
    p=argparse.ArgumentParser();p.add_argument('--train',required=True);p.add_argument('--dev',required=True);p.add_argument('--out',required=True);p.add_argument('--mode',choices=['native','local','cross'],required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--length',type=int,default=512);p.add_argument('--batch',type=int,default=8);p.add_argument('--bytes',type=int,default=100663296);p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--block',type=int,default=32);p.add_argument('--save-every',type=int,default=1000);a=p.parse_args()
    if not torch.cuda.is_available():raise SystemExit('CUDA required: no CPU fallback')
    if a.bytes%(a.batch*a.length):raise ValueError('budget must divide batch*length')
    train,ti,th,trainsha=load(a.train);dev,di,dh,devsha=load(a.dev)
    if ti&di or th&dh:raise ValueError('train/dev overlap by ID or exact text')
    train=[d for d in train if len(d)>a.length]
    if not train or not any(len(d)>1 for d in dev):raise ValueError('insufficient documents')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    cfg=vars(a)|{'train_sha256':trainsha,'dev_sha256':devsha,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'training_documents':len(train),'development_documents':len(dev)}
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed);rng=random.Random(a.seed);base=NativeLM();model=base if a.mode=='native' else CrossLayer(base,mode=a.mode,block=a.block);model.cuda();opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    steps=a.bytes//(a.batch*a.length);torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.perf_counter();model.train()
    with (out/'progress.jsonl').open('w') as f:
        for i in range(1,steps+1):
            x,y=train_batch(train,rng,a.batch,a.length,'cuda');opt.zero_grad(set_to_none=True);z=model(x);loss=F.cross_entropy(z.flatten(0,1).float(),y.reshape(-1));loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            if i%100==0 or i==steps:
                f.write(json.dumps({'step':i,'targets':i*a.batch*a.length,'train_loss':loss.item()})+'\n');f.flush()
            if i%a.save_every==0 or i==steps:torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'step':i,'python_rng':rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},out/'latest.pt')
    torch.cuda.synchronize();elapsed=time.perf_counter()-t;peak=torch.cuda.max_memory_allocated();metrics=evaluate(model,dev,a.length,'cuda');metrics.update({'parameters':sum(p.numel() for p in model.parameters()),'training_seconds':elapsed,'training_targets':a.bytes,'train_targets_per_second':a.bytes/elapsed,'peak_training_allocated_bytes':peak});(out/'result.json').write_text(json.dumps(metrics,indent=2));print(metrics)
if __name__=='__main__':main()
