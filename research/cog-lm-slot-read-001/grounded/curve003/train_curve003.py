"""Pinned real WikiText continuation with isolated holdouts and restart custody."""
import argparse,bisect,collections,copy,hashlib,io,json,math,random,statistics,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import foundation as f
import foundation_next as n
import curve as base
import confirm_recipe as confirm
from chunk_parity import ARMS,DATA,MODEL,NATIVE,implementation,sha,tri
from confirm_recipe import ATT,DEV
B=8; T=768; STRIDE=T+1; SEED=90401
PLAN=(128,768,3072,8192)
CLOCKS=(30,60,120,240,480,900)
LR={'cog':2e-5,'attention':8e-5}
CAP={'cog':1600,'attention':520}
def jd(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def h(x):return hashlib.sha256(jd(x)).hexdigest()
def put(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_bytes(jd(x));tmp.replace(p)
def log(*x):print(*x,flush=True)
def windows(pool):
    lengths=np.array([len(v)-512 for _,v in pool],dtype=np.int64)
    rng=np.random.default_rng(9301); ii=rng.choice(len(pool),p=lengths/lengths.sum(),size=(1200,B))
    offsets=np.asarray([[rng.integers(lengths[i]) for i in rr] for rr in ii])
    assert hashlib.sha256(np.stack([ii,offsets]).astype('<i8').tobytes()).hexdigest()=='856f1268b130550e3e5fb11b3504ebb346235553bc9ed0ed658f1b569b981dca'
    foundation=n.next_draw(pool)
    assert n.hash_draw(foundation)=='e70942ac329ad1c3af85f3c5877a7100c32f6005a26321baf9f8f3e8acc8fea1'
    existing=collections.defaultdict(list)
    for i,j in list(zip(ii.ravel(),offsets.ravel()))+f.batches(pool)+foundation:
        existing[int(i)].append((int(j),int(j)+513))
    eligible=[(i,row) for i,row in enumerate(pool) if len(row[1])>T]
    compact=[row for _,row in eligible]
    seen=set()
    cal=confirm.draw(compact,90317,2048*B,seen)
    assert confirm.digest([(compact[i][0],j) for i,j in cal])==confirm.OLD_DRAW
    # Conservatively exclude all windows planned by both completed tuning runs,
    # not just their consumed prefixes.
    for seed in confirm.SEEDS: confirm.draw(compact,seed,confirm.MAX*B,seen)
    for k,j in seen: existing[eligible[k][0]].append((j,j+STRIDE))
    possible=[]
    for i,(_,v) in enumerate(pool):
        spans=sorted(existing.get(i,()))
        ends=[];maxend=0
        for a,b in spans:
            maxend=max(maxend,b);ends.append(maxend)
        starts=[a for a,_ in spans]
        for j in range(0,len(v)-T,STRIDE):
            k=bisect.bisect_left(starts,j+STRIDE)
            if k and ends[k-1]>j:continue
            possible.append((i,j))
    assert len(possible)>=PLAN[-1]*B
    random.Random(SEED).shuffle(possible)
    chosen=possible[:PLAN[-1]*B]
    assert len(set(chosen))==len(chosen)
    return chosen,len(possible)
def main():
    p=argparse.ArgumentParser()
    for k in ('wiki','dev','parents','out','cache'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--limit',type=int,choices=PLAN,default=PLAN[-1]); a=p.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    assert (sha(a.wiki),sha(a.dev))==(DATA,DEV)
    a.out.mkdir(parents=True,exist_ok=True)
    pool=[(k,v) for k,v in f.docs(a.wiki) if len(v)>512]
    dev=f.docs(a.dev)
    assert len(dev)==60 and all(len(b)>T for _,b in dev)
    draw,nwin=windows(pool)
    proto=dict(name='COG-LM-CURVE-003',plan=PLAN,draw_hash=h([[pool[i][0],j] for i,j in draw]),
               documents=len({i for i,_ in draw}),available_windows=nwin,native_targets=PLAN[-1]*B*T,
               unique_source_positions_between_windows=True,context=T,batch=B,seed=SEED,lr=LR,caps=CAP,
               schedule='64-step linear warmup from 50% of fixed LR, then stable; no decay fork in this curve',
               train_corpus=DATA,dev_corpus=DEV,parents={'cog':MODEL,'attention':ATT},
               evaluated_split='prior WikiText DEV only; no official TEST',
               hardware=torch.cuda.get_device_name(),precision=torch.get_float32_matmul_precision(),torch=str(torch.__version__))
    log('CURVE3_PROTOCOL',json.dumps(proto,separators=(',',':')))
    panels=[torch.tensor([list(v[:T+1]) for _,v in dev[j:j+4]],device='cuda') for j in range(0,len(dev),4)]
    def evaluate(m):
        m.eval()
        result=[]
        with torch.inference_mode():
            for x in panels:
                z=m(x[:,:-1])
                loss=F.cross_entropy(z.flatten(0,1),x[:,1:].reshape(-1),reduction='none')
                result.extend(float(x)/math.log(2) for x in loss.reshape(len(x),T).mean(1).cpu())
        m.train();return dict(bpb=statistics.mean(result),article_bpb=result)
    out={arm:{} for arm in LR}
    def reset_opt(m,arm,s):
        o=torch.optim.AdamW(m.parameters(),lr=LR[arm],fused=True);o.load_state_dict(copy.deepcopy(s));return o
    def recover(arm,limit):
        for k in reversed(PLAN):
            if k>limit:continue
            place=a.cache/'weights'/arm/str(k)
            if list(place.glob('capture/*.pickle')):
                ch,raw=base.persist(None,place,f'curve3:{arm}:{k}',read=True)
                c=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu')
                assert (c['arm'],c['step'],c['proto']['draw_hash'])==(arm,k,proto['draw_hash'])
                return c
        src=a.parents/(arm+'-2400.pt');assert sha(src)==proto['parents'][arm]
        p=torch.load(src,weights_only=True,map_location='cpu')
        assert p['arm']==arm and p['step']==2400 and {int(x['step']) for x in p['optimizer']['state'].values()}=={4200}
        return dict(model=p['model'],optimizer=p['optimizer'],step=0,train_s=0.,clocks={},baseline=None)
    for endpoint in PLAN:
        if endpoint>a.limit:break
        for arm in ('cog','attention'):
            slot=a.cache/'receipts'/arm/str(endpoint)
            dest=a.out/f'{arm}-{endpoint}.json'
            if list(slot.glob('capture/*.pickle')):
                _,raw=base.persist(None,slot,f'curve3:receipt:{arm}:{endpoint}',read=True)
                row=json.loads(raw); assert (row['step'],row['arm'],row['draw_hash'])==(endpoint,arm,proto['draw_hash'])
                out[arm][endpoint]=row;put(dest,row);continue
            c=recover(arm,endpoint)
            start=c['step'];cs=c['train_s'];clocks=c['clocks']; bs=c['baseline']
            m=tri.build('17m',('H' if arm=='cog' else 'A')*12,9301)
            m.load_state_dict(c['model']);m.cuda();m.train();o=reset_opt(m,arm,c['optimizer'])
            del c
            with implementation(ARMS['combined'] if arm=='cog' else NATIVE):
                if bs is None:bs=evaluate(m)
                for step in range(start+1,endpoint+1):
                    torch.cuda.synchronize();begin=time.perf_counter()
                    x=torch.tensor([list(pool[i][1][j:j+STRIDE]) for i,j in draw[(step-1)*B:step*B]],device='cuda')
                    for group in o.param_groups:group['lr']=LR[arm]*(0.5+0.5*min((step-1)/63,1))
                    o.zero_grad(set_to_none=True)
                    z=m(x[:,:-1]);loss=F.cross_entropy(z.flatten(0,1),x[:,1:].reshape(-1))
                    loss.backward();gg=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);o.step()
                    torch.cuda.synchronize();cs+=time.perf_counter()-begin
                    if step%128==0:log('CURVE3_PROGRESS',arm,step,round(cs,3),float(loss.detach()),float(gg))
                    new=[k for k in CLOCKS if k<=cs and str(k) not in clocks]
                    if new:
                        q=evaluate(m)
                        for k in new:clocks[str(k)]=dict(step=step,train_s=cs,dev=q)
                    if cs>CAP[arm]:raise RuntimeError('Training time cap reached; preserve completed milestones')
                devscore=evaluate(m)
            checkpoint=a.out/'WORKING.pt'
            if endpoint==start:
                cksha,_=base.persist(None,a.cache/'weights'/arm/str(endpoint),f'curve3:{arm}:{endpoint}',read=True)
            else:
                torch.save(dict(arm=arm,step=endpoint,train_s=cs,clocks=clocks,baseline=bs,proto=proto,
                                model=m.state_dict(),optimizer=o.state_dict()),checkpoint)
                cksha,_=base.persist(checkpoint,a.cache/'weights'/arm/str(endpoint),f'curve3:{arm}:{endpoint}')
                checkpoint.unlink()
            row=dict(arm=arm,step=endpoint,draw_hash=proto['draw_hash'],byte_targets=endpoint*B*T,train_s=cs,
                     baseline=bs,dev=devscore,clocks=clocks,checkpoint_sha256=cksha)
            put(dest,row);base.persist(dest,slot,f'curve3:receipt:{arm}:{endpoint}');out[arm][endpoint]=row
            log('CURVE3_MILESTONE',arm,endpoint,round(devscore['bpb'],8),cksha)
            del o,m
        if any(out[arm][endpoint]['dev']['bpb']>out[arm][endpoint]['baseline']['bpb']+.05 for arm in LR):
            raise RuntimeError('Matched development safeguard triggered')
    put(a.out/'COMPLETE.json',dict(proto=proto,results=out))
    log('CURVE3_COMPLETE')
if __name__=='__main__':main()
