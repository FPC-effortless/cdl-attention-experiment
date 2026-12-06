f28d94372f2cfb3ad8814f48c0a95ded9ead7ae3e41ffa9fd357a1fec2125138  chunk_drift.py
"""Multi-batch GPU training-drift gate for the grouped/affine COG implementation."""
import argparse,copy,hashlib,json,math,random,statistics,time
from pathlib import Path
import torch
import torch.nn.functional as F
from chunk_parity import ARMS,DATA,MODEL,flatten,implementation,sha,tri
DEV='002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca'
SEED=874311
STEPS=16
BATCH=8
MODES=('reference','scan','combined')
LENS=(512,768)
LIMITS=dict(train_loss_abs=1e-3,dev_bpb_abs=0.005,logit_rms=0.010,
            logit_top1_agreement=0.99,carry_rms=0.010)
def main():
    p=argparse.ArgumentParser()
    for n in ('wiki','dev','parent','out'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args()
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    assert (sha(a.wiki),sha(a.dev),sha(a.parent))==(DATA,DEV,MODEL)
    parent=torch.load(a.parent,map_location='cpu',weights_only=True)
    assert parent['arm']=='cog' and parent['step']==2400
    assert {int(v['step']) for v in parent['optimizer']['state'].values()}=={4200}
    print('DRIFT_VERIFIED_INPUTS',flush=True)
    rng=random.Random(SEED)
    # Uniform reservoir over the full eligible pinned TRAIN, then fixed windows.
    docs=[];n=0
    with a.wiki.open() as f:
        for line in f:
            x=json.loads(line);s=x['text'].encode()
            if len(s)<769: continue
            n+=1
            j=len(docs) if len(docs)<512 else rng.randrange(n)
            if j<512:
                if j==len(docs):docs.append((x['id'],s))
                else:docs[j]=(x['id'],s)
    assert len(docs)==512
    rng.shuffle(docs)
    assert len({k for k,_ in docs})==512
    val=[]
    with a.dev.open() as f:
        for l in f:
            x=json.loads(l);q=x['text'].encode()
            if len(q)>=769:val.append(q[:769])
            if len(val)==8:break
    assert len(val)==8
    def batch(rows):return torch.tensor([list(q) for q in rows],device='cuda',dtype=torch.long)
    def rms(a,b):
        return float((a.float()-b.float()).square().mean().sqrt())
    def build():
        m=tri.build('17m','H'*12,9301);m.load_state_dict(parent['model'],strict=True);m.cuda()
        o=torch.optim.AdamW(m.parameters(),lr=4e-5,fused=True)
        o.load_state_dict(copy.deepcopy(parent['optimizer']))
        for g in o.param_groups:g.update(lr=4e-5,fused=True,foreach=False)
        return m,o
    cases={}
    r=dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),precision=torch.get_float32_matmul_precision(),
           seed=SEED,steps=STEPS,batch=BATCH,limits=LIMITS,train_hash=DATA,dev_hash=DEV,parent=MODEL,cases=cases)
    def save():
        tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(a.out)
    for ii,T in enumerate(LENS):
        pairs={m:build() for m in MODES}
        rows=[];draw=[];probes={}
        cases[T]=dict(rows=rows,probes=probes)
        vx=batch([x[:T+1] for x in val])
        def probe():
            ans={}
            for mode,(m,_) in pairs.items():
                m.eval()
                with implementation(ARMS[mode]),torch.inference_mode():
                    _,carry=m(vx[:,:T//2],carry=True)
                    out,tail=m(vx[:,T//2:T],state=carry,carry=True)
                    bpb=float(F.cross_entropy(out.flatten(0,1),vx[:,T//2+1:T+1].reshape(-1)))/math.log(2)
                    ans[mode]=(out.cpu(),[x.cpu() for x in flatten(tail)],bpb)
                m.train()
            base=ans.pop('reference')
            return {key:dict(dev_bpb=val[2],ref_bpb=base[2],dev_bpb_abs=abs(val[2]-base[2]),
                            logit_rms=rms(val[0],base[0]),
                            logit_top1_agreement=float((val[0].argmax(-1)==base[0].argmax(-1)).float().mean()),
                            carry_rms=max(rms(x,y) for x,y in zip(val[1],base[1],strict=True)))
                    for key,val in ans.items()}
        probes[0]=probe()
        for step in range(1,STEPS+1):
            q=[]
            for key,raw in docs[ii*STEPS*BATCH+(step-1)*BATCH:ii*STEPS*BATCH+step*BATCH]:
                j=rng.randrange(len(raw)-T);draw.append((key,j))
                q.append(raw[j:j+T+1])
            x=batch(q)
            one={}
            order=MODES[(step-1)%3:]+MODES[:(step-1)%3]
            for mode in order:
                m,o=pairs[mode]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                begin=time.perf_counter()
                with implementation(ARMS[mode]):
                    o.zero_grad(set_to_none=True)
                    z=m(x[:,:-1]);loss=F.cross_entropy(z.flatten(0,1),x[:,1:].reshape(-1))
                    loss.backward()
                    grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                    o.step()
                torch.cuda.synchronize()
                one[mode]=dict(seconds=time.perf_counter()-begin,loss=float(loss.detach()),
                               grad=float(grad),peak_allocated=torch.cuda.max_memory_allocated())
                del z,loss,grad
            rows.append(dict(step=step,order=list(order),arms=one))
            if step in (4,8,16):probes[step]=probe()
            if step in (4,8,16):
                save()
                print('DRIFT_PROGRESS',T,step,flush=True)
        case=cases[T]
        case['draw_hash']=hashlib.sha256(json.dumps(draw,separators=(',',':')).encode()).hexdigest()
        case['summary']={}
        for mode in MODES[1:]:
            maxloss=max(abs(s['arms'][mode]['loss']-s['arms']['reference']['loss']) for s in rows)
            v=[q[mode] for q in probes.values()]
            timing=rows[4:]  # discard first four fixed warmup steps
            names=('dev_bpb_abs','logit_rms','carry_rms','logit_top1_agreement')
            meters={k:(min if k=='logit_top1_agreement' else max)(p[k] for p in v) for k in names}
            meters['train_loss_abs']=maxloss
            case['summary'][mode]=dict(**meters,pass_gate=all(
                meters[k]>=v if k=='logit_top1_agreement' else meters[k]<=v for k,v in LIMITS.items()),
                median_ms=1000*statistics.median(s['arms'][mode]['seconds'] for s in timing),
                ref_median_ms=1000*statistics.median(s['arms']['reference']['seconds'] for s in timing),
                paired_median_ratio=statistics.median(s['arms']['reference']['seconds']/s['arms'][mode]['seconds'] for s in timing))
        print('DRIFT_SUMMARY',T,json.dumps(case['summary']),flush=True)
        save()
        del pairs,m,o
    print('DRIFT_COMPLETE',flush=True)
if __name__=='__main__':main()
