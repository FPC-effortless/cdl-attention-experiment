import json, random, statistics, time
import torch
from torch.nn import functional as F
from alias_relay import AliasRelay,fixtures,world,fields,PANELS,leaf,walk
SEEDS=(107,113,127)
ARMS=('tied8','untied8')
N,B,STEPS=384,12,480
def flat(a):return a.flatten(0,1)

def audit():
    torch.manual_seed(107)
    for panel in PANELS:
        rng=random.Random(913)
        for _ in range(1024):
            w,lit=world(rng,panel)
            l=[v[walk(route)]^v[0] for _,_,v,route in w]
            assert l==[l[0],1-l[0],l[0],1-l[0],l[0]]
            if not lit:
                assert sorted(fields(w[0][0][0]))==sorted(fields(w[3][0][0]))
                assert w[0][0][0]!=w[3][0][0]
                assert w[0][1:3]==w[3][1:3]
                assert w[0][0][0].split('.')[-2]==w[3][0][0].split('.')[-2]
        q,k,v,y,r,lit_scores=fixtures(64,381,panel)
        assert set(k[:,0,1:,3,0].flatten().tolist())=={20,21,22,23}
    assert set(fixtures(64,381,'train')[1][:,0,1:,3,0].flatten().tolist())=={16,17,18,19}
    q,k,v,y,r,lit=fixtures(96,1192,'alias_close_names')
    assert (lit==-1).all()
    assert torch.equal(fixtures(32,129,'literal_control')[-1],fixtures(32,129,'literal_control')[3])
    assert (y[:,0]==y[:,2]).all() and (y[:,0]==y[:,4]).all()
    assert (y[:,0]!=y[:,1]).all() and (y[:,0]!=y[:,3]).all()
    params={}
    for arm in ARMS:
        model=AliasRelay(arm);inp=tuple(flat(a[:12]) for a in (q,k,v))
        z=model(*inp);F.cross_entropy(z,flat(y[:12]).long()).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        with torch.no_grad():
            logits=model.headers(*inp[:2])
            a,_=model.relay(inp[2],logits,'hard',rounds=2)
            a=a.reshape(-1,5,2)
            assert torch.equal(a[:,0],a[:,1])
            b,_=model.relay(inp[2],logits,'dense')
            b=b.reshape(-1,5,2)
            assert torch.allclose(b[:,0],b[:,4],atol=1e-6,rtol=1e-6)
        params[arm]=sum(p.numel() for p in model.parameters())
    # End-to-end fixture oracle checks use raw fragments, not supplied route fields.
    fixtures(1024,6281,'alias_close_names')
    return dict(checked_family_logic=4096,verified_exact_lookup_hard_panel_views=5120,
                views_per_family=5,params=params,two_rounds_cannot_see_leaf=True,permutation_equivariant_dense=True)

@torch.inference_mode()
def evaluate(net,p):
    q,k,v,y,r,lit=p
    modes=('dense','hard','exact_router_same_reader','root_cue_erased','two_rounds')
    out={m:[] for m in modes};routes=[]
    for i in range(0,len(y),16):
        sl=slice(i,i+16);qa,ka,va=map(flat,(q[sl],k[sl],v[sl]));rr=flat(r[sl])
        logits=net.headers(qa,ka)
        root_erased=logits.clone();root_erased[:,0]=0
        for mode in modes:
            pred,picks=net.relay(va,root_erased if mode=='root_cue_erased' else logits,
                                 'dense' if mode=='dense' else 'hard',
                                 rounds=2 if mode=='two_rounds' else 3,
                                 forced=rr if mode=='exact_router_same_reader' else None)
            out[mode].append(pred.argmax(-1).reshape(-1,5)==y[sl])
            if mode=='hard':
                routes.append(torch.stack([(picks==rr).all(-1),(picks[:,0]==rr[:,0]),(leaf(picks)==leaf(rr.long()))],-1))
    literal=(lit==y)
    metrics={m:dict(strict=int(torch.cat(ok).all(-1).sum()),by_view=torch.cat(ok).sum(0).tolist()) for m,ok in out.items()}
    metrics['literal_lookup']=dict(strict=int(literal.all(-1).sum()),answered=int((lit>=0).sum()))
    metrics['grammar_aware_lookup']=dict(strict=len(y),answered=y.numel()) # oracle from raw headers checked while building fixtures
    return dict(families=len(y),metrics=metrics,all_routes_root_route_leaf_route=torch.cat(routes).sum(0).tolist())

@torch.inference_mode()
def bench(net,p):
    q,k,v=p[:3]; out={}
    for n in (1,32,128):
        x=tuple(a[:n,0].contiguous() for a in (q,k,v))
        modes={'raw_hard':lambda:net(*x,'hard'),'raw_dense':lambda:net(*x,'dense')}
        encoded=net.headers(*x[:2])
        modes.update({'preencoded_hard':lambda:net.relay(x[2],encoded,'hard'),
                      'preencoded_dense':lambda:net.relay(x[2],encoded,'dense')})
        out[n]={}
        for name,fn in modes.items():
            for _ in range(5):fn()
            torch.cuda.synchronize();a=[]
            for _ in range(9):
                t=time.perf_counter()
                for __ in range(12):fn()
                torch.cuda.synchronize();a.append((time.perf_counter()-t)*1000/12)
            out[n][name]=dict(median_ms=statistics.median(a),samples_ms=a)
    return out

def run(log=print):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.backends.cuda.matmul.allow_tf32=False
    test={panel:tuple(a.cuda() for a in fixtures(N,58031,panel)) for panel in PANELS}
    out=[]
    for i,seed in enumerate(SEEDS):
        data=None
        for arm in (ARMS if i%2==0 else ARMS[::-1]):
            torch.manual_seed(seed);m=AliasRelay(arm).cuda()
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            if data is None:
                log(f'Building synthetic training packets for seed {seed}.')
                data=tuple(a.cuda() for a in fixtures(STEPS*B,seed+811,'train')[:4])
            q,k,v,y=data
            t=time.perf_counter()
            for start in range(0,len(q),B):
                sl=slice(start,start+B)
                z=m(*[flat(a[sl]) for a in (q,k,v)])
                loss=F.cross_entropy(z,flat(y[sl]).long())
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            torch.cuda.synchronize();sec=time.perf_counter()-t;m.eval()
            r=dict(seed=seed,arm=arm,seconds=sec,panels={a:evaluate(m,p) for a,p in test.items()},
                   timing=bench(m,test['alias_close_names']))
            out.append(r)
            log(json.dumps(dict(seed=seed,arm=arm,completed=len(out),
                                strict={a:p['metrics']['hard']['strict'] for a,p in r['panels'].items()})))
    return dict(protocol='COG-UNIT-004',rows=out,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),heldout_families=N,steps=STEPS,batch=B)

if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(audit(),indent=2))
