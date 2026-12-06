"""GPU-only image-caption pretraining stage for COG-MIRAGE-51M-001.
Requires real audited manifests and explicit recipe. No implicit budget or CPU fallback.
Downstream multitask training is a separate stage and is not implemented here.
"""
import argparse,hashlib,json,math,os,time,platform
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from pairs import Pairs,collate,sha_file
from model import CogPerception,parameter_report

class BatchStream:
    def __init__(self,n,batch,seed,start,stop):
        self.n=n;self.batch=batch;self.seed=seed;self.start=start;self.stop=stop
    def __len__(self):return self.stop-self.start
    def __iter__(self):
        epoch=-1;perm=None
        for i in range(self.start,self.stop):
            pos=i*self.batch;left=self.batch;rows=[]
            while left:
                e,off=divmod(pos,self.n)
                if e!=epoch:epoch=e;perm=torch.randperm(self.n,generator=torch.Generator().manual_seed(self.seed+epoch))
                take=min(left,self.n-off);rows.extend(perm[off:off+take].tolist());pos+=take;left-=take
            yield rows

def check_recipe(r):
    required=['seed','batch','accum','updates','lr','warmup','decay','min_lr_ratio','beta1','beta2','weight_decay','clip','precision','max_caption_bytes','eval_every','checkpoint_every','workers','scope']
    if any(k not in r for k in required):raise ValueError('all recipe fields must be explicit')
    if r['scope'] not in ('recipe_calibration','pretraining'):raise ValueError('invalid scope')
    if any(int(r[k])!=r[k] or r[k]<1 for k in ('batch','accum','updates','max_caption_bytes','eval_every','checkpoint_every')):raise ValueError('invalid positive integer field')
    if r['precision'] not in ('bf16','fp32'):raise ValueError('explicit supported precision required')
    if not 0<=r['warmup']<r['updates'] or not 0<=r['decay']<=r['updates']-r['warmup']:raise ValueError('invalid warmup/decay')
    if not 0<r['lr'] or not 0<=r['min_lr_ratio']<=1 or not 0<r['clip'] or not 0<=r['beta1']<1 or not 0<=r['beta2']<1 or not 0<=r['weight_decay']:raise ValueError('invalid optimizer recipe')
def lr(r,step):
    if r['warmup'] and step<=r['warmup']:return r['lr']*step/r['warmup']
    if r['decay'] and step>r['updates']-r['decay']:
        f=(step-(r['updates']-r['decay']))/r['decay']
        return r['lr']*(r['min_lr_ratio']+(1-r['min_lr_ratio'])*.5*(1+math.cos(math.pi*f)))
    return r['lr']
def forward(m,x,ids,precision):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
        memory=m.encode_semantic(x.cuda(non_blocking=True))
        logits,_=m.language(ids.cuda(non_blocking=True),memory)
    return logits
def ce(m,x,ids,target,precision):
    logits=forward(m,x,ids,precision)
    return F.cross_entropy(logits.float().flatten(0,1),target.cuda(non_blocking=True).flatten(),ignore_index=-100,reduction='sum')
@torch.inference_mode()
def validate(m,ds,r):
    m.eval();total=0.;n=0
    loader=DataLoader(ds,batch_size=r['batch'],shuffle=False,collate_fn=collate,num_workers=r['workers'],pin_memory=True)
    for x,ids,t,idx,raw,used in loader:total+=ce(m,x,ids,t,r['precision']).item();n+=int((t!=-100).sum())
    m.train();return {'dev_nll':total/n,'dev_native_targets':n,'dev_bits_per_target':total/n/math.log(2),'dev_records':len(ds)}
def save(path,ck):
    tmp=path.with_suffix('.tmp');torch.save(ck,tmp);os.replace(tmp,path)
def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['relational','attention'],required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--train',type=Path,required=True);p.add_argument('--dev',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--recipe',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');p.add_argument('--profile-only',action='store_true');a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required, no fallback')
    r=json.loads(a.recipe.read_text());check_recipe(r)
    if r['precision']=='bf16' and not torch.cuda.is_bf16_supported():raise RuntimeError('requested BF16 unsupported')
    audit=json.loads(a.audit.read_text())
    for split,path in [('train',a.train),('dev',a.dev)]:
        if audit['splits'][split]['manifest_sha256']!=sha_file(path):raise ValueError('audit/manifest mismatch')
    if not a.profile_only and r['scope']=='pretraining':
        # A reviewer must supply actual evidence paths/digests. The script cannot prove adequacy.
        for key in ['recipe_calibration_report','dataset_contamination_review','gpu_budget_review']:
            ref=r.get(key)
            if not isinstance(ref,dict) or not Path(ref.get('path','')).is_file() or sha_file(Path(ref['path']))!=ref.get('sha256'):raise ValueError('missing reviewed '+key)
    torch.manual_seed(r['seed']);torch.cuda.manual_seed_all(r['seed'])
    train=Pairs(a.root,a.train,r['max_caption_bytes']);dev=Pairs(a.root,a.dev,r['max_caption_bytes'])
    if len(train)!=audit['splits']['train']['records'] or len(dev)!=audit['splits']['dev']['records']:raise ValueError('record count mismatch')
    m=CogPerception(a.mode).cuda().train()
    # Only actual caption path is trainable in stage one; dense heads and region-only path remain intact.
    active={'stem','coord','norm','units','mem_key','mem_value','language'}
    for name,module in m.named_children():
        if name not in active:module.requires_grad_(False)
    m.language.region.requires_grad_(False)
    params=[p for p in m.parameters() if p.requires_grad]
    meta={'mode':a.mode,'recipe_sha256':sha_file(a.recipe),'audit_sha256':sha_file(a.audit),'train_sha256':sha_file(a.train),'dev_sha256':sha_file(a.dev),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'parameters':parameter_report(m),'active_trainable_parameters':sum(p.numel() for p in params),'scope':r['scope'],'pretrain_input':'real captions, byte targets including EOS, masked padding'}
    if a.profile_only:
        # Training-shaped backward on real images, but no optimizer and no weight update.
        rows=next(iter(BatchStream(len(train),r['batch'],r['seed'],0,1)));x,ids,t,*_=collate([train[i] for i in rows])
        from torch.profiler import profile,ProfilerActivity
        m.zero_grad(set_to_none=True);ce(m,x,ids,t,r['precision']).backward();torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats();m.zero_grad(set_to_none=True)
        start=time.perf_counter();ce(m,x,ids,t,r['precision']).backward();torch.cuda.synchronize();elapsed=time.perf_counter()-start
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True,with_flops=True) as prof:
            m.zero_grad(set_to_none=True);ce(m,x,ids,t,r['precision']).backward();torch.cuda.synchronize()
        ops=[{'op':e.key,'count':e.count,'supported_flops':int(e.flops or 0)} for e in prof.key_averages()]
        a.out.mkdir(parents=True,exist_ok=False)
        report={'meta':meta,'scope':'GPU forward/backward profile only','records':len(rows),'native_targets':int((t!=-100).sum()),'seconds':elapsed,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'supported_flops_sum':sum(v['supported_flops'] for v in ops),'ops':ops}
        (a.out/'profile.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='ops'}),flush=True);return
    opt=torch.optim.AdamW(params,lr=r['lr'],betas=(r['beta1'],r['beta2']),weight_decay=r['weight_decay'])
    start=0;seen=torch.zeros(len(train),dtype=torch.bool);records=targets=raw_bytes=used_bytes=0;order='00'*32
    if a.resume:
        ck=torch.load(a.out/'latest.pt',map_location='cpu',weights_only=False)
        if ck['meta']!=meta:raise ValueError('resume configuration mismatch')
        m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
        start=ck['step'];seen=ck['seen'];records,targets,raw_bytes,used_bytes=ck['counts'];order=ck['order']
    else:
        a.out.mkdir(parents=True,exist_ok=False);(a.out/'run.json').write_text(json.dumps(meta,indent=2));(a.out/'recipe.json').write_text(json.dumps(r,indent=2))
    stream=BatchStream(len(train),r['batch'],r['seed']+100000,start*r['accum'],r['updates']*r['accum'])
    loader=iter(DataLoader(train,batch_sampler=stream,collate_fn=collate,num_workers=r['workers'],pin_memory=True))
    for step in range(start+1,r['updates']+1):
        batches=[next(loader) for _ in range(r['accum'])];nt=sum(int((v[2]!=-100).sum()) for v in batches)
        opt.zero_grad(set_to_none=True);rate=lr(r,step)
        for group in opt.param_groups:group['lr']=rate
        loss_sum=0.
        for x,ids,t,idx,raw,used in batches:
            z=ce(m,x,ids,t,r['precision']);(z/nt).backward();loss_sum+=z.detach().item()
            seen[idx]=True;records+=len(idx);raw_bytes+=raw;used_bytes+=used
            order=hashlib.sha256(bytes.fromhex(order)+np.asarray(idx,dtype='<i8').tobytes()).hexdigest()
        gn=torch.nn.utils.clip_grad_norm_(params,r['clip'],error_if_nonfinite=True);opt.step();targets+=nt
        row={'step':step,'lr':rate,'train_nll':loss_sum/nt,'grad_norm':float(gn),'records_seen':records,'distinct_manifest_records_seen':int(seen.sum()),'native_targets_seen':targets,'raw_caption_bytes_seen':raw_bytes,'used_caption_bytes_seen':used_bytes,'order_chain_sha256':order,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated()}
        if step%r['eval_every']==0 or step==r['updates']:row.update(validate(m,dev,r))
        with (a.out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
        if step%r['checkpoint_every']==0 or step==r['updates']:
            save(a.out/'latest.pt',{'meta':meta,'step':step,'model':m.state_dict(),'optimizer':opt.state_dict(),'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'seen':seen,'counts':[records,targets,raw_bytes,used_bytes],'order':order})
if __name__=='__main__':main()
