"""Matched TRI language-model continuation on pinned, real WikiText data."""
import argparse, collections, hashlib, io, json, math, os, shutil, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import bootstrap as b
import curve as c
import grounded_train as g

PLAN=(0,300,900,1800)
SEED,L,B=9833,512,8
def stage(root):
    src=root/'historical';src.mkdir(parents=True,exist_ok=True)
    for nm,h in b.FILES.items(): b.get(b.BASE+b.TRI+'/'+b.PREFIX+nm,src/nm,h)
    man=json.loads((src/'WIKITEXT_MANIFEST.json').read_text())
    packed=root/'packed'
    if not all((packed/(k+'.jsonl')).exists() for k in ('train','dev')):
        shards=root/'parquet';shards.mkdir(exist_ok=True)
        for nm,v in man['input_files'].items():b.get(v['url'],shards/nm,v['sha256'])
        if packed.exists():shutil.rmtree(packed)
        subprocess.run([sys.executable,'-u',str(src/'pack.py'),str(shards),str(packed)],check=True)
    for k in ('train','dev'):
        assert b.sha(packed/(k+'.jsonl'))==man[k]['sha256']
    return packed,man
def docs(p):
    with p.open() as f:return [(j['id'],j['text'].encode()) for j in map(json.loads,f)]
def batches(pool):
    # Deterministically choose unique (article, offset) pairs; do not repeat original exact windows.
    lens=np.array([len(v)-L for _,v in pool],dtype=np.int64)
    mass=lens/lens.sum();base=np.random.default_rng(9301)
    original=base.choice(len(pool),p=mass,size=(1200,B))
    origpos=np.asarray([[base.integers(lens[i]) for i in rr] for rr in original])
    assert hashlib.sha256(np.stack([original,origpos]).astype('<i8').tobytes()).hexdigest()=='856f1268b130550e3e5fb11b3504ebb346235553bc9ed0ed658f1b569b981dca'
    seen=set(zip(original.ravel(),origpos.ravel()))
    got=[];rng=np.random.default_rng(SEED)
    while len(got)<PLAN[-1]*B:
        for i in rng.choice(len(pool),p=mass,size=4096):
            j=int(rng.integers(lens[i]))
            if (i,j) not in seen:
                seen.add((i,j));got.append((int(i),j))
                if len(got)==PLAN[-1]*B:break
    assert len(set(got))==len(got)
    return got
def num_params(m):return sum(p.numel() for p in m.parameters())
@torch.inference_mode()
def measure(m,dev,device):
    m.eval();results=[]
    for st in range(0,len(dev),4):
        panel=dev[st:st+4];tokens=g.enc([x[:1025] for _,x in panel],device)
        z=m(tokens[:,:-1]); losses=F.cross_entropy(z.flatten(0,1),tokens[:,1:].reshape(-1),reduction='none').reshape(len(panel),1024)
        sl=losses.sum(1).cpu().tolist()
        sgroup=g.enc([x[:448] for _,x in panel],device);vals,stt=m(sgroup,carry=True)
        outputs=[bytearray() for _ in panel]
        for j in range(32):
            pp=vals[:,-1,:].argmax(1)
            for y,v in zip(outputs,pp.tolist()):y.append(v if v<256 else 0)
            if j!=31:vals,stt=m(pp[:,None],state=stt,carry=True)
        for (name,data),los,out in zip(panel,sl,outputs):
            target=data[448:480];raw=bytes(out)
            match=0
            for left,right in zip(raw,target):
                if left!=right:break
                match+=1
            results.append(dict(id=name,bpb=los/1024/math.log(2),greedy32_exact=raw==target,prefix_bytes=match,distinct_bytes=len(set(raw)),output_sha256=g.digest(raw)))
    return results
def save_state(root, cache, arm, step, meta, m, opt):
    f=root/(arm+'.snapshot.pending');torch.save(dict(meta=meta,step=step,arm=arm,model=m.state_dict(),optimizer=opt.state_dict()),f)
    h,bb=c.persist(f,cache/'weights'/arm/str(step),f'foundation:{arm}:{step}')
    del bb;f.unlink()
    siblings=sorted((x for x in (cache/'weights'/arm).iterdir() if x.name.isdigit()),key=lambda x:int(x.name))
    for q in siblings[:-1]:shutil.rmtree(q)
    return h
def state(cache,arm):
    slots=(cache/'weights'/arm)
    for x in sorted((y for y in slots.glob('*') if y.name.isdigit()),key=lambda y:int(y.name),reverse=True):
        try: h,bb=c.persist(None,x,f'foundation:{arm}:{x.name}',read=True)
        except FileNotFoundError:continue
        z=torch.load(io.BytesIO(bb),map_location='cpu',weights_only=True)
        assert (z['arm'],z['step'])==(arm,int(x.name));return z
def run(a):
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high' if a.device=='cuda' else 'highest')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.device=='cuda':
        assert torch.cuda.is_available() and a.cache
    pool=[(k,v) for k,v in docs(a.packed/'train.jsonl') if len(v)>L];dev=docs(a.packed/'dev.jsonl')
    assert len(dev)==60 and all(len(v)>=1025 for _,v in dev)
    assert not ({k for k,_ in dev}&{k for k,_ in pool})
    assert b.sha(a.packed/'train.jsonl')=='3347bf23ce03e788044f237434fc41af369734532c64a8cc9186a2d62681c273'
    assert b.sha(a.packed/'dev.jsonl')=='002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca'
    draw=batches(pool);meta=dict(protocol='COG-LM-FOUNDATION-001',data=dict(train=b.sha(a.packed/'train.jsonl'),dev=b.sha(a.packed/'dev.jsonl')),code=b.sha(Path(__file__)),parents=c.PINS,draw=hashlib.sha256(np.asarray(draw,dtype='<i8').tobytes()).hexdigest(),batch=B,window=L,seed=SEED,plan=PLAN)
    c.emit('FOUNDATION_PROTOCOL',json.dumps(meta),str(torch.__version__),a.device)
    for limit in ((1,) if a.smoke else PLAN):
      for arm in c.ARMS:
        rc=a.out/f'{arm}-{limit}.json'
        rs=a.cache/'receipts'/arm/str(limit) if a.cache else None
        if rs and rs.exists():
            try:
                _,bb=c.persist(None,rs,f'foundation:receipt:{arm}:{limit}',read=True)
                d=json.loads(bb);assert d['meta']==json.loads(json.dumps(meta));g.put(rc,d);continue
            except FileNotFoundError:pass
        m=c.model(arm,a.parents,a.device)
        opt=torch.optim.AdamW(m.parameters(),lr=.0004,betas=(.9,.95),weight_decay=.01,fused=a.device=='cuda')
        start=0
        prev=state(a.cache,arm) if a.cache and limit else None
        if prev:
            assert prev['meta']==meta and prev['step']<=limit
            start=prev['step'];m.load_state_dict(prev['model']);opt.load_state_dict(prev['optimizer']);del prev
        m.train();losses=[];t=time.monotonic()
        for step in range(start+1,limit+1):
            bs=[pool[i][1][j:j+L+1] for i,j in draw[(step-1)*B:step*B]]
            x=g.enc(bs,a.device)
            lr=.0004*min(step/50,1)*(.2+.8*(1+math.cos(math.pi*max(step-50,0)/(PLAN[-1]-50)))/2)
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True);z=m(x[:,:-1])
            loss=F.cross_entropy(z.flatten(0,1),x[:,1:].reshape(-1));loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();losses.append(loss.item())
            if step==1 or step%120==0:c.emit('FOUNDATION_STEP',arm,step,loss.item(),grad.item())
            if a.cache and step%120==0 and step<limit:
                h=save_state(a.out,a.cache,arm,step,meta,m,opt);c.emit('FOUNDATION_ROLLING',arm,step,h)
        sec=time.monotonic()-t
        rows=measure(m,dev[:4] if a.smoke else dev,a.device)
        q=dict(meta=meta,arm=arm,step=limit,from_step=start,train_seconds=sec,mean_train_nll=statistics.mean(losses) if losses else None,params=num_params(m),rows=rows,device=torch.cuda.get_device_name() if a.device=='cuda' else 'CPU',summary=dict(bpb=statistics.mean(r['bpb'] for r in rows),greedy32_exact=sum(r['greedy32_exact'] for r in rows),mean_prefix_bytes=statistics.mean(r['prefix_bytes'] for r in rows),n=len(rows)))
        if a.cache and start!=limit:q['checkpoint_sha256']=save_state(a.out,a.cache,arm,limit,meta,m,opt)
        g.put(rc,q)
        if rs:
            h,_=c.persist(rc,rs,f'foundation:receipt:{arm}:{limit}');c.emit('FOUNDATION_RECEIPT',arm,limit,h)
        c.emit('FOUNDATION_EVAL',arm,limit,json.dumps(q['summary']))
        del m,opt
    c.emit('FOUNDATION_DONE')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--parents',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--packed',type=Path);p.add_argument('--cache',type=Path)
    p.add_argument('--device',default='cuda',choices=('cuda','cpu'));p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if not a.packed:a.packed,_=stage(a.out)
    run(a)
