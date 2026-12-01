"""No-fit engineering qualification. Run from this directory, CPU PyTorch."""
import hashlib, io, json, platform, time, statistics
from pathlib import Path
import torch
from torch.nn import functional as F
from model import NativeLM, D, count
from molt import LoopMemory, MODES, Carry

torch.set_num_threads(1)
SEEDS=(5101,5107,5113); K=4; TOL=2e-5
rows=[]; details=[]
def tensors(x):
    if isinstance(x,torch.Tensor): return [x]
    if isinstance(x,Carry): return tensors(x.native)+tensors(x.prefix)
    if isinstance(x,(list,tuple)): return [y for a in x for y in tensors(a)]
    return []
def size(x): return sum(y.numel()*y.element_size() for y in tensors(x))
def error(a,b):
    aa,bb=tensors(a),tensors(b)
    if len(aa)!=len(bb) or any(x.shape!=y.shape for x,y in zip(aa,bb)): return float('inf')
    return max((float((x-y).abs().max()) if x.numel() else 0. for x,y in zip(aa,bb)),default=0.)
def check(kind,seed,mode,name,value,limit):
    rows.append(dict(backbone=kind,seed=seed,mode=mode,test=name,value=value,limit=limit,passed=value<=limit))
def reload(x):
    buf=io.BytesIO();torch.save(dict(native=x.native,prefix=x.prefix,schedule=x.schedule,depth=x.depth),buf);buf.seek(0)
    return Carry(**torch.load(buf,weights_only=True))
def timing(f):
    for _ in range(3): f()
    out=[]
    for _ in range(10):
        a=time.perf_counter_ns();f();out.append((time.perf_counter_ns()-a)/1e6)
    return out

for kind in ('HH','U'):
 for seed in SEEDS:
    torch.manual_seed(seed);m=LoopMemory(NativeLM(kind)).eval()
    x=torch.randint(0,256,(2,13));changed=x.clone();changed[:,8:]=(changed[:,8:]+73)%256
    with torch.no_grad():
        ref,ns=m.base(x,carry=True)
        for mode in MODES:
            z,c=m(x,mode=mode,k=K)
            z0,c0=m(x,mode=mode,k=0)
            check(kind,seed,mode,'zero_depth_logits',error(z0,ref),0)
            check(kind,seed,mode,'native_state_isolation',error(c.native,ns),0)
            q,_=m(changed,mode=mode,k=K)
            check(kind,seed,mode,'suffix_causality',error(z[:,:8],q[:,:8]),TOL)
            a,ca=m(x[:,:5],mode=mode,k=K);b,cb=m(x[:,5:],ca,mode=mode,k=K)
            check(kind,seed,mode,'chunk_logits',error(z,torch.cat((a,b),1)),TOL)
            check(kind,seed,mode,'chunk_state',error(c,cb),TOL)
            r,cr=m(x[:,5:],reload(ca),mode=mode,k=K)
            check(kind,seed,mode,'restored_logits',error(b,r),0)
            check(kind,seed,mode,'restored_state',error(cb,cr),0)
            _,long=m(x.repeat(1,7),mode=mode,k=K)
            check(kind,seed,mode,'state_growth_bytes',abs(size(c)-size(long)),0)
            timings=timing(lambda:m(x[:,:1],ca,mode=mode,k=K))
            details.append(dict(backbone=kind,seed=seed,mode=mode,params=count(m),base_params=count(m.base),carry_bytes_batch2=size(c),decode_ms=timings))
            if mode in ('separate','depth_separate'):
                za,cs=m(x,mode=mode,k=K,read_all=True)
                check(kind,seed,mode,'skip_decoder_logits',error(z,za),0)
                check(kind,seed,mode,'skip_decoder_state',error(c,cs),0)
            if mode in ('depth','depth_separate'):
                ze,_=m(x,mode=mode,k=K,erase_depth=True)
                details[-1]['depth_ablation_max_logit_delta']=error(z,ze)
            for k in (1,2,4,8,16):
                zk,ck=m(x,mode=mode,k=k)
                check(kind,seed,mode,f'finite_depth_{k}',int(not torch.isfinite(zk).all()),0)
        # fixed versus online hybrid is measured, not asserted equivalent
        _,hc=m.hybrid_prefill(x[:,:5],K);zh,hh=m(x[:,5:],hc,mode='prefix',k=K,schedule='online')
        zf,fc=m(x,mode='prefix',k=K)
        hs=[];cc=hc
        for t in range(5,13):
            u,cc=m(x[:,t:t+1],cc,mode='prefix',k=K,schedule='online');hs.append(u)
        check(kind,seed,'prefix_online','online_chunk_logits',error(zh,torch.cat(hs,1)),TOL)
        check(kind,seed,'prefix_online','online_chunk_state',error(hh,cc),TOL)
        details.append(dict(backbone=kind,seed=seed,mode='prefix_online',carry_bytes_batch2=size(hh),fixed_vs_hybrid_max_logit_delta=error(zh,zf[:,5:]),decode_ms=timing(lambda:m(x[:,:1],hc,mode='prefix',k=K,schedule='online'))))
    # exact isolated adapter causality: previous-depth branch never reads current/future position.
    h0=torch.randn(2,13,D); anchor=h0.clone(); old=torch.randn_like(h0,requires_grad=True)
    prev=torch.cat((old.new_zeros((2,1,D)),old[:,:-1]),1)
    p=m.step(h0,anchor,prev);g=torch.autograd.grad(p[:,6].sum(),old)[0]
    check(kind,seed,'prefix','same_and_future_gradient',float(g[:,6:].abs().max()),0)
    check(kind,seed,'prefix','earlier_gradient_missing',int(g[:,5].abs().max()==0),0)
    m.train();
    for mode in MODES:
        m.zero_grad(set_to_none=True);z,_=m(x,mode=mode,k=K);loss=F.cross_entropy(z[:,:-1].reshape(-1,256),x[:,1:].reshape(-1));loss.backward()
        check(kind,seed,mode,'finite_gradients',sum(int(not torch.isfinite(p.grad).all()) for p in m.parameters() if p.grad is not None),0)
        active=['transition.weight','gate.weight','norm.weight'] if mode!='direct' else []
        if mode in ('depth','depth_separate'): active+=['depth_write.weight','depth_read.weight']
        if mode in ('prefix','separate','depth_separate'): active+=['decoder.weight']
        named=dict(m.named_parameters());check(kind,seed,mode,'missing_active_adapter_grad',sum(int(named[n].grad is None or named[n].grad.abs().max()==0) for n in active),0)

base_blob=hashlib.sha1(f'blob {Path("model.py").stat().st_size}\0'.encode()+Path('model.py').read_bytes()).hexdigest()
assert base_blob=='31c3555521469425d884c700aed01b48c4fab50e'
summary=dict(status='PASS' if all(r['passed'] for r in rows) else 'FAIL',scope='random-initialized engineering checks, zero training fits',source_blob=base_blob,torch=torch.__version__,python=platform.python_version(),tests=len(rows),passed=sum(r['passed'] for r in rows),failed=[r for r in rows if not r['passed']],rows=rows,details=details,sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ('model.py','molt.py','audit.py','PROTOCOL.md')})
Path('AUDIT.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps({k:summary[k] for k in ('status','scope','tests','passed','failed','sha256')},indent=2));
for mode in (*MODES,'prefix_online'):
    for kind in ('HH','U'):
        ds=[r for r in details if r['mode']==mode and r['backbone']==kind];print(kind,mode,'B/batch2',ds[0]['carry_bytes_batch2'],'median ms',statistics.median([statistics.median(r['decode_ms']) for r in ds]),'ablation',max((r.get('depth_ablation_max_logit_delta',0) for r in ds)),'hybrid delta',max((r.get('fixed_vs_hybrid_max_logit_delta',0) for r in ds)))
raise SystemExit(0 if summary['status']=='PASS' else 1)
