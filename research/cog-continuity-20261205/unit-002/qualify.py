import hashlib,json,statistics,time
import torch
from torch.nn import functional as F
from relay import Relay, fixtures, target, leaf, flatten, W, D
SEEDS=(107,113,127)
STEPS,B,N=480,32,768

def audit():
    torch.manual_seed(7)
    net=Relay().eval()
    train,_=fixtures(8192,33)
    even=train[1][:,0,:7].gt(0).sum(-1)%2
    assert (even==0).all()
    for near in (False,True):
        panel,y=fixtures(2048,71,held=True,near=near)
        v,q,k=flatten(panel)
        assert (q[:,:7].gt(0).sum(-1)%2==1).all()
        cand=k[:,1:].reshape(-1,7,2,W)
        assert (cand.gt(0).sum(-1)%2==1).all()
        assert torch.all((q[:,:7,None]==cand).all(-1).sum(-1)==1)
        assert (cand[:,:,0]!=cand[:,:,1]).sum(-1).min()==2
        if near: assert ((cand[:,:,0]!=cand[:,:,1]).sum(-1)==2).all()
        dest=leaf(target(q,k)).reshape(-1,5)
        assert set(dest.flatten().tolist())==set(range(7,15))
        assert ((dest[:,0]!=dest[:,3])&(dest[:,0]!=dest[:,4])).all()
        # Independent Python traversal, never consumed by the learned model.
        for raw,a,b,l in zip(v.tolist(),q.tolist(),k.tolist(),y.flatten().tolist()):
            node=0
            for _ in range(3):
                c=2*node+1
                assert (a[node]==b[c])!=(a[node]==b[c+1])
                node=c+int(a[node]==b[c+1])
            assert int(raw[node][1]!=raw[0][1])==l
        with torch.no_grad():
            sample=tuple(z[:160] for z in (v,q,k))
            h=net(*sample,'hard')
            f=net(*sample,'dense').reshape(-1,5,2)
            assert torch.allclose(f[:,0],f[:,4],atol=2e-7,rtol=1e-6)
            exact=net(*sample,'exact',trace=True)[1]
            assert torch.equal(exact,target(*sample[1:]))
            r=net(*sample,'hard',cycles=2).reshape(-1,5,2)
            assert torch.equal(r[:,0],r[:,1])
            st=net.init(sample[0]).tanh()
            s,_=net.advance(st,*sample[1:],0,'hard')
            st[:,14]+=4
            edited,_=net.advance(st,*sample[1:],0,'hard')
            assert torch.equal(s[:,3:6],edited[:,3:6])
            for i in (1,2):s,_=net.advance(s.clone(),*sample[1:],i,'hard')
            assert torch.equal(net.out(s[:,0]),h)
            # Route choice cannot depend on payload by construction.
            _,rh=net(*sample,'hard',trace=True)
            _,rv=net(-sample[0],*sample[1:],'hard',trace=True)
            assert torch.equal(rh,rv)
        net.train()
        st=net(*sample,'st')
        assert torch.allclose(st,h,atol=3e-7,rtol=1e-6)
        F.cross_entropy(st,y.flatten()[:160]).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        net.zero_grad(set_to_none=True);net.eval()
    return dict(heldout_families=4096,heldout_views=20480,training_fixtures_checked=8192,params=sum(p.numel() for p in net.parameters()),state_fp32_bytes=15*D*4,headers_fp32_bytes=2*15*W*4,exact_resume_same_inputs=True,route_scores=14,payload_transforms=dict(dense=14,hard=7))

@torch.inference_mode()
def score(net,x,y,mode,cycles=3):
    net.eval()
    oks=[]; route=[]; per_level=[[],[],[]]; votes=[]
    for start in range(0,len(y),64):
        z=flatten(tuple(s[start:start+64] for s in x))
        out,pick=net(*z,mode,cycles,trace=True)
        pred=out.argmax(-1).reshape(-1,5)
        votes.append(pred)
        oks.append(pred==y[start:start+64])
        if cycles==3:
            true=target(*z[1:]);eq=pick==true
            route.append((leaf(pick)==leaf(true)).reshape(-1,5))
            for j,(i,k) in enumerate(((0,1),(1,3),(3,7))):per_level[j].append(eq[:,i:k].flatten())
    ok=torch.cat(oks);v=torch.cat(votes)
    result=dict(strict=int(ok.all(-1).sum()),views=ok.sum(0).tolist(),n=len(y),subtree_exchange_consistency=int((v[:,0]==v[:,4]).sum()))
    if route:
        rt=torch.cat(route)
        result.update(route_n=rt.numel(),route_match=int(rt.sum()),strict_route=int(rt.all(-1).sum()),all_receiver_route_match_by_level=[int(torch.cat(l).sum()) for l in per_level])
    return result

@torch.inference_mode()
def bench(net,mode):
    net.eval(); report={}
    for n in (1,64,256):
        x,_=fixtures(n,29,held=True)
        inp=tuple(a[:,0].contiguous().cuda() for a in x)
        for _ in range(10):net(*inp,mode)
        torch.cuda.synchronize();a=[]
        for _ in range(7):
            t=time.perf_counter()
            for __ in range(20):net(*inp,mode)
            torch.cuda.synchronize();a.append((time.perf_counter()-t)*50)
        report[n]={"median_ms":statistics.median(a),"samples_ms":a}
    return report

def run(log=print):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no model fits on CPU.')
    torch.backends.cuda.matmul.allow_tf32=False
    panels={}
    for name,near in [('unseen_tags',False),('unseen_near_collision',True)]:
        data,y=fixtures(N,58013,held=True,near=near)
        panels[name]=tuple(t.cuda() for t in data),y.cuda()
    out=[]
    for i,seed in enumerate(SEEDS):
        x,y=fixtures(STEPS*B,seed+811);x=tuple(t.cuda() for t in x);y=y.cuda()
        arms=('dense','st') if i%2==0 else ('st','dense')
        for arm in arms:
            torch.manual_seed(seed)
            net=Relay().cuda()
            opt=torch.optim.AdamW(net.parameters(),lr=.003)
            t=time.perf_counter()
            for start in range(0,len(y),B):
                z=flatten(tuple(a[start:start+B] for a in x))
                loss=F.cross_entropy(net(*z,arm),y[start:start+B].flatten())
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            torch.cuda.synchronize()
            sec=time.perf_counter()-t; net.eval()
            row=dict(seed=seed,arm=arm,seconds=sec,metrics={})
            mode='dense' if arm=='dense' else 'hard'
            for name,(vx,vy) in panels.items():
                row['metrics'][name]={a:score(net,vx,vy,a) for a in dict.fromkeys((mode,'hard','exact','blank_cue','reverse','zero'))}
                row['metrics'][name]['two_rounds']=score(net,vx,vy,mode,cycles=2)
            row['timing']={a:bench(net,a) for a in dict.fromkeys((mode,'hard'))}
            out.append(row)
            log(json.dumps(dict(seed=seed,arm=arm,completed=len(out),strict=row['metrics']['unseen_tags'][mode]['strict'])))
    return dict(protocol='COG-UNIT-002',seeds=SEEDS,steps=STEPS,batch=B,heldout=N,device=torch.cuda.get_device_name(),torch=str(torch.__version__),rows=out)

if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(audit(),indent=2))
