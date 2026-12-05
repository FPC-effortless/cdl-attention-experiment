"""Confidence-gated fixed-neighborhood relay; no change to main COG."""
import json, math, statistics, time
import torch
from torch import nn
from torch.nn import functional as F
from parent_relay import Relay, fixtures, target, leaf, flatten, D, W, LEVELS

SEEDS=(107,113,127)
ARMS=('untied5','tied5','tied8')
N, V, B, STEPS = 768, 256, 32, 480

class Router(Relay):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        rank=8 if arm=='tied8' else 5
        if arm!='untied5':
            self.q=nn.ModuleList(nn.Linear(W,rank,bias=False) for _ in LEVELS)
            del self.k
            self.log_scale=nn.Parameter(torch.full((3,),math.log(8.)))
    def scores(self,q,k,i):
        if self.arm=='untied5':
            return (self.q[i](q).unsqueeze(-2)*self.k[i](k)).sum(-1)*5**-.5
        a=F.normalize(self.q[i](q),dim=-1,eps=1e-6)
        b=F.normalize(self.q[i](k),dim=-1,eps=1e-6)
        return (a.unsqueeze(-2)*b).sum(-1)*self.log_scale[i].clamp(0,math.log(64.)).exp()

    def hop(self,state,cues,tags,i,mode,threshold):
        s,e=LEVELS[i]
        old=state[:,s:e]
        k=tags[:,2*s+1:2*e+1].reshape(-1,e-s,2,W)
        child=state[:,2*s+1:2*e+1].reshape(-1,e-s,2,D)
        q=cues[:,s:e]
        if mode=='exact':
            logits=(q.unsqueeze(-2)*k).sum(-1)
        else:
            logits=self.scores(q,k,i)
        pick=logits.argmax(-1)
        gap=(logits[...,0]-logits[...,1]).abs()
        fetch=(gap<=threshold) if mode in ('adaptive','shadow') else torch.full_like(pick,mode=='dense',dtype=torch.bool)
        if mode=='dense':
            message=(self.msg[i](child).tanh()*logits.softmax(-1)[...,None]).sum(-2)
        else:
            primary=child.gather(2,pick[...,None,None].expand(-1,-1,1,D)).squeeze(2)
            message=self.msg[i](primary).tanh()
            if mode in ('adaptive','shadow'):
                p=gap.sigmoid().reshape(-1,1)
                m=message.reshape(-1,D)
                if mode=='adaptive':
                    # Actual work skips confident secondary transforms. Dynamic
                    # compaction/scatter is timed, including CUDA nonzero sync.
                    idx=torch.nonzero(fetch.flatten(),as_tuple=False).flatten()
                    batch_idx,node_idx=torch.div(idx,e-s,rounding_mode="floor"),idx%(e-s)
                    c=p.index_select(0,idx); m1=m.index_select(0,idx)
                    secondary=child[batch_idx,node_idx,1-pick[batch_idx,node_idx]]
                    m2=self.msg[i](secondary).tanh()
                    message=m.index_copy(0,idx,c*m1+(1-c)*m2).reshape_as(message)
                else:
                    # Full-compute numerical reference with same decision rule.
                    secondary=child.gather(2,(1-pick)[...,None,None].expand(-1,-1,1,D)).squeeze(2)
                    mixed=(p*m+(1-p)*self.msg[i](secondary.reshape(-1,D)).tanh()).reshape_as(message)
                    message=torch.where(fetch[...,None],mixed,message)
        update=old+self.gate[i](old).sigmoid()*self.update[i](torch.cat([old,message],-1)).tanh()
        return torch.cat([state[:,:s],update,state[:,e:]],1),(pick,gap,fetch)

    def forward(self,v,q,k,mode='dense',threshold=0.,trace=False):
        s=self.init(v).tanh();trace_data=[]
        for i in range(3):
            s,step=self.hop(s,q,k,i,mode,threshold)
            if trace:trace_data.append(step)
        out=self.out(s[:,0])
        if not trace:return out
        return out,tuple(torch.cat(a[::-1],dim=1) for a in zip(*trace_data))

def jitter(panel,alpha):
    # Move each valid cue alpha of the way toward the *other* advertisement.
    # Done solely in the input generator. No uncorrupted cue or pointer is
    # passed to the model. The raw full-space dot control stays exact at alpha<.5.
    v,q,k=panel
    candidates=k[:,:,1:].reshape(len(v),v.shape[1],7,2,W)
    ident=(q[:,:,:7,None]==candidates).all(-1)
    assert ident.sum(-1).eq(1).all()
    other=(candidates*(~ident)[...,None]).sum(-2)
    out=q.clone();out[:,:,:7]=(1-alpha)*q[:,:,:7]+alpha*other
    return v,out,k

def sample(n,seed,held,near=False,alpha=0.):
    data,y=fixtures(n,seed,held=held,near=near)
    x=jitter(data,alpha) if alpha else data
    return x,y,target(*flatten(data)[1:]).reshape(n,5,7)

@torch.inference_mode()
def scores(net,packet,mode,t=0.):
    x,y,r=packet; n=len(y); oks=[]; paths=0; admitted=0; falls=0; confident_wrong=0; gaps=[]
    for start in range(0,n,64):
        s=slice(start,start+64)
        z=flatten(tuple(a[s] for a in x))
        logits,(picked,gap,fetch)=net(*z,mode,t,trace=True)
        rt=r[s].flatten(0,1)
        same=picked==rt
        ok=(logits.argmax(-1)==y[s].flatten()).reshape(-1,5)
        oks.append(ok)
        paths+=int((leaf(picked)==leaf(rt)).sum())
        safe=(same|fetch)
        cur=torch.zeros(len(rt),dtype=torch.long,device=rt.device)
        all_cover=torch.ones_like(cur,dtype=torch.bool)
        for _ in range(3):
            all_cover&=safe.gather(1,cur[:,None]).squeeze(1)
            cur=2*cur+1+rt.gather(1,cur[:,None]).squeeze(1)
        admitted+=int(all_cover.sum());falls+=int(fetch.sum());confident_wrong+=int((~same&~fetch).sum())
        if mode=='hard':gaps.append(gap.flatten())
    ok=torch.cat(oks)
    return dict(strict=int(ok.all(-1).sum()),n=n,per_view=ok.sum(0).tolist(),top1_leaf=paths,
                true_path_included=admitted,views=5*n,second_payloads=falls,receivers=35*n,
                one_peer_wrong=confident_wrong),gaps

def calibrate(net,panel_a,panel_b):
    # Query scores depend only on static cues/tags, so hard-pass margins suffice.
    gaps=torch.cat(scores(net,panel_a,'hard')[1]+scores(net,panel_b,'hard')[1])
    grid=sorted(set([-1.]+torch.quantile(gaps,torch.linspace(0,1,21,device=gaps.device)).tolist()))
    rows=[]
    for t in grid:
        results=[scores(net,p,'shadow',t)[0] for p in [panel_a,panel_b]]
        strict=[r['strict']/r['n'] for r in results]
        cost=max(r['second_payloads']/r['receivers'] for r in results)
        rows.append(dict(threshold=t,strict=strict,max_second_fraction=cost,pass_validation=(min(strict)>=.90 and cost<=.35)))
    good=[r for r in rows if r['pass_validation']]
    best=min(good,key=lambda r:(r['max_second_fraction'],-min(r['strict']),r['threshold'])) if good else max(rows,key=lambda r:(min(r['strict']),-r['max_second_fraction'],-r['threshold']))
    return best,rows

@torch.inference_mode()
def timing(net,panel,threshold):
    x=panel[0]; results={}
    for batch in (1,64,256):
        data=tuple(a[:batch,0].contiguous() for a in x)
        r={}
        for mode in ('dense','hard','adaptive','shadow'):
            for _ in range(12):net(*data,mode,threshold)
            torch.cuda.synchronize()
            measures=[]
            for _ in range(25):
                before=time.perf_counter()
                for __ in range(16):net(*data,mode,threshold)
                torch.cuda.synchronize()
                measures.append((time.perf_counter()-before)*1000/16)
            r[mode]=dict(p50_ms=statistics.median(measures),p95_block_mean_ms=sorted(measures)[math.ceil(.95*len(measures))-1],samples_ms=measures)
        results[str(batch)]=r
    return results

@torch.inference_mode()
def audit():
    torch.manual_seed(71)
    n=128;p=sample(n,58017,True,True); x,y,route=p
    outcomes={}
    for arm in ARMS:
        net=Router(arm).eval(); z=flatten(x)
        raw=net(*z,'exact',trace=True)[1][0]
        assert torch.equal(raw,route.flatten(0,1))
        for t in (-1.,.1,5.,100.):
            a,ta=net(*z,'adaptive',t,trace=True);b,tb=net(*z,'shadow',t,trace=True)
            assert torch.allclose(a,b,atol=1e-6,rtol=1e-6)
            assert all(torch.equal(u,v) for u,v in zip(ta,tb))
        a=net(*z,'adaptive',-1.); b=net(*z,'hard')
        assert torch.equal(a,b)
        assert torch.allclose(net(*z,'adaptive',100.),net(*z,'dense'),atol=2e-6,rtol=1e-6)
        outcomes[arm]=sum(a.numel() for a in net.parameters())
    calibration=[sample(12,31107,True,a) for a in (False,True)]
    best,rows=calibrate(net,*calibration)
    assert best in rows and rows[0]["max_second_fraction"]==0. and rows[-1]["max_second_fraction"]==1.
    with torch.inference_mode(False),torch.enable_grad():
        for arm in ARMS:
            model=Router(arm); xb,yb,_=sample(12,117,False)
            F.cross_entropy(model(*flatten(xb)),yb.flatten()).backward()
            assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    raw=Router('tied5').eval()
    z,y,rt=sample(n,58017,True,True,.35)
    assert torch.equal(raw(*flatten(z),'exact',trace=True)[1][0],rt.flatten(0,1))
    mid=jitter(x,.5)[1]
    assert torch.equal(mid[:,0],mid[:,3]) and (y[:,0]!=y[:,3]).all()
    # Finite codebook sanity test, fixed untrained parameters; not language data.
    tags=2*((torch.arange(256)[:,None]>>torch.arange(W))&1).float()-1
    d=(tags[:,None]!=tags[None]).sum(-1)
    pairs=(d>0)&(d%2==0);near=d==2
    matrix=torch.randn(5,W,generator=torch.Generator().manual_seed(79))
    def quantize(t):
        # Symmetric per-vector INT8 rounding; float dot accumulation for audit.
        s=t.abs().amax(-1,keepdim=True).clamp_min(1e-9)
        return (127*t/s).round()
    exhaustive={}
    for kind in ('shared_rank5_fp64','shared_rank5_bf16_storage','shared_rank5_int8_storage','five_coordinates_only'):
        h=tags[:,:5].double() if kind=='five_coordinates_only' else tags.double()@matrix.double().T
        if 'bf16' in kind:h=h.to(torch.bfloat16).double()
        if 'int8' in kind:h=quantize(h)
        h=F.normalize(h,dim=-1);dots=h@h.T
        margin=dots.diag()[:,None]-dots
        exhaustive[kind]=dict(pairs=int(pairs.sum()),ties_or_reversals=int((margin[pairs]<=1e-12).sum()),
                              distance2_pairs=int(near.sum()),distance2_ties_or_reversals=int((margin[near]<=1e-12).sum()),minimum_margin=float(margin[pairs].min()))
    return dict(checked_relay_views=5*n,params=outcomes,hard_dense_endpoints=True,exact_midpoint_ambiguity=True,
                compact_vs_shadow=True,exhaustive=exhaustive)

def run(log=print):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    def gpu(p):
        x,y,rt=p
        return tuple(a.cuda() for a in x),y.cuda(),rt.cuda()
    val=[gpu(sample(V,31107,True,n)) for n in (False,True)]
    test=[gpu(sample(N,78037,True,n,alpha)) for n,alpha in ((False,0.),(True,0.),(True,.35))]
    out=[]
    for i,seed in enumerate(SEEDS):
        x,y,_=gpu(sample(STEPS*B,seed+811,False))
        for arm in ARMS[i:]+ARMS[:i]:
            torch.manual_seed(seed);net=Router(arm).cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.003)
            for j in range(0,len(y),B):
                a=flatten(tuple(z[j:j+B] for z in x)); b=y[j:j+B].flatten()
                loss=F.cross_entropy(net(*a),b)
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            net.eval()
            best,frontier=calibrate(net,*val)
            cut=best['threshold'];metrics={}
            for name,panel in zip(('unseen','near_collision','near_soft_cue'),test):
                metrics[name]={m:scores(net,panel,m,cut)[0] for m in ('dense','hard','shadow','exact')}
                # Match adaptive and shadow output on a fixed batch containing all views.
                z=flatten(tuple(t[:64] for t in panel[0]))
                with torch.inference_mode():
                    assert torch.allclose(net(*z,'adaptive',cut),net(*z,'shadow',cut),atol=4e-6,rtol=2e-6)
            row=dict(arm=arm,seed=seed,threshold=best,validation_frontier=frontier,metrics=metrics,
                     timing=timing(net,test[1],cut))
            out.append(row)
            log(json.dumps(dict(completed=len(out),arm=arm,seed=seed,near_strict=metrics['near_collision']['shadow']['strict'],cut=cut)))
    return dict(protocol='COG-UNIT-003',rows=out,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                steps=STEPS,batch=B,validation_families=V,test_families=N)

if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(audit(),indent=2))
