"""Frozen two-draw confirmation of the two nearest continuation recipes per family."""
import argparse,copy,hashlib,json,math,random,statistics,time
from pathlib import Path
import torch
import torch.nn.functional as F
from chunk_parity import ARMS,DATA,MODEL,NATIVE,implementation,sha,tri
DEV='002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca'
ATT='a7a0a3245698a1d79849c20087f3028c3bcbf59d712135b7a466249936e7fd49'
OLD_DRAW='d39decb93de0ddcdf332a245eb90f0aa3daf2423089c78b5ce9d7ac9c8b46579'
SEEDS=(90331,90337)
M=(48,96,192,256)
W=(8,16,32)
CAP=40.0; T=768; B=8; MAX=4096
LR={'cog':2e-5,'attention':8e-5}
def digest(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def draw(pool,seed,count,seen):
    rng=random.Random(seed); slots=[]
    for i in range(len(pool)):
        j=len(slots) if len(slots)<4096 else rng.randrange(i+1)
        if j<4096:
            if j==len(slots):slots.append(i)
            else:slots[j]=i
    out=[]
    while len(out)<count:
        i=slots[rng.randrange(len(slots))];j=rng.randrange(len(pool[i][1])-T)
        if (i,j) not in seen:seen.add((i,j));out.append((i,j))
    return out
def main():
    p=argparse.ArgumentParser()
    for k in ('wiki','dev','parents','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    assert (sha(a.wiki),sha(a.dev))==(DATA,DEV)
    states={}
    for arm,pin in [('cog',MODEL),('attention',ATT)]:
        f=a.parents/(arm+'-2400.pt');assert sha(f)==pin
        s=torch.load(f,weights_only=True,map_location='cpu')
        assert (s['arm'],s['step'])==(arm,2400) and {int(e['step']) for e in s['optimizer']['state'].values()}=={4200}
        states[arm]=s
    print('CONFIRM_INPUTS_VERIFIED',flush=True)
    def read(p):
        with p.open() as f:
            for l in f:
                v=json.loads(l);b=v['text'].encode()
                if len(b)>T:yield str(v['id']),b
    pool=list(read(a.wiki))
    def dh(d):return digest([(pool[i][0],j) for i,j in d])
    used=set()
    assert dh(draw(pool,90317,2048*B,used))==OLD_DRAW
    draws={seed:draw(pool,seed,MAX*B,used) for seed in SEEDS}
    assert len(used)==(2048+len(SEEDS)*MAX)*B
    dev=sorted(read(a.dev),key=lambda p:hashlib.sha256(('recipe-001:'+p[0]).encode()).digest())
    assert len(dev)==60 and hashlib.sha256(json.dumps([[v[0] for v in fold] for fold in (dev[:40],dev[40:])]).encode()).hexdigest()=='3078adba278fad22b250f8cbc3156dceb6e8628ff2c4898350f1e9da391c4bb8'
    def enc(rows):return torch.tensor([list(q) for q in rows],device='cuda',dtype=torch.long)
    vd={name:[enc([q[1][:T+1] for q in src[j:j+4]]) for j in range(0,len(src),4)] for name,src in [('tune',dev[:40]),('guard',dev[40:])]}
    def evaluate(m,name):
        m.eval();out=[]
        with torch.inference_mode():
            for x in vd[name]:
                z=m(x[:,:-1])
                n=F.cross_entropy(z.flatten(0,1),x[:,1:].reshape(-1),reduction='none')
                out.extend(q/math.log(2) for q in n.reshape(len(x),T).mean(1).cpu().tolist())
        m.train()
        return dict(bpb=statistics.mean(out),rows=out)
    def build(arm):
        s=states[arm]
        m=tri.build('17m',('H' if arm=='cog' else 'A')*12,9301)
        m.load_state_dict(s['model'],strict=True);m.cuda()
        o=torch.optim.AdamW(m.parameters(),lr=LR[arm],fused=True)
        o.load_state_dict(copy.deepcopy(s['optimizer']))
        for q in o.param_groups:q.update(lr=LR[arm],fused=True,foreach=False)
        return m,o
    modes={'cog':ARMS['combined'],'attention':NATIVE}
    order=[(SEEDS[0],'cog',8),(SEEDS[0],'attention',16),(SEEDS[0],'cog',16),(SEEDS[0],'attention',8),
           (SEEDS[1],'attention',8),(SEEDS[1],'cog',16),(SEEDS[1],'attention',16),(SEEDS[1],'cog',8)]
    protocol=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),precision='high FP32',
                  context=T,seeds=SEEDS,cap_s=CAP,time_milestones_s=W,microbatch=B,data_milestones=M,order=order,
                  lr=LR,draw_hashes={s:dh(d) for s,d in draws.items()},parent={'cog':MODEL,'attention':ATT},
                  selection='lower mean 40-article equal-time endpoint BPB over both fresh draws within model; report the per-draw rankings and guard endpoints. No final TEST.')
    print('CONFIRM_PROTOCOL',json.dumps(protocol,separators=(',',':')),flush=True)
    result=dict(protocol=protocol,baseline={},trials=[],winners={})
    def save():
        temp=a.out.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(a.out)
    for arm in LR:
        m,o=build(arm)
        with implementation(modes[arm]):
            result['baseline'][arm]={k:evaluate(m,k) for k in vd}
        del m,o
    for seed,arm,b in order:
        m,o=build(arm); m.train(); acc=b//B;sp=0.;n=0;d=draws[seed]; points={}; clocks={};trace=[]
        with implementation(modes[arm]):
            while sp<CAP and n+acc<=MAX:
                torch.cuda.synchronize();now=time.perf_counter()
                o.zero_grad(set_to_none=True)
                ls=[]
                for _ in range(acc):
                    x=enc([pool[i][1][j:j+T+1] for i,j in d[n*B:(n+1)*B]])
                    n+=1
                    z=m(x[:,:-1]);q=F.cross_entropy(z.flatten(0,1),x[:,1:].reshape(-1))
                    (q/acc).backward();ls.append(q.detach())
                g=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);o.step()
                torch.cuda.synchronize();elapsed=time.perf_counter()-now;sp+=elapsed
                trace.append((n,elapsed,float(torch.stack(ls).mean()),float(g)))
                new=[t for t in W if sp>=t and t not in clocks]
                if n in M or new:
                    v=dict(microbatches=n,seconds=sp,dev=evaluate(m,'tune'))
                    if n in M:points[n]=v
                    for t in new:clocks[t]=v
            end={k:evaluate(m,k) for k in vd}
        v=dict(seed=seed,arm=arm,batch=b,microbatches=n,byte_targets=n*T*B,updates=n//acc,seconds=sp,
               draw_hash=dh(d[:n*B]),points=points,clocks=clocks,end=end,steps=trace)
        result['trials'].append(v);save()
        print('CONFIRM_TRIAL',seed,arm,b,n,round(sp,5),round(end['tune']['bpb'],8),flush=True)
        del m,o
    for arm in LR:
        means={b:statistics.mean(v['end']['tune']['bpb'] for v in result['trials'] if v['arm']==arm and v['batch']==b) for b in (8,16)}
        result['winners'][arm]=dict(batch=min(means,key=means.get),means=means)
    save();print('CONFIRM_COMPLETE',flush=True)
if __name__=='__main__':main()
