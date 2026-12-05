"""No-fit preflight and optional approved CUDA-only matched pilot."""
import json,statistics,time
import torch
from torch.nn import functional as F
from units import Units,make_families,reached
ARMS=('sparse','dense','local')
SEEDS=(107,113,127)
D=16; STEPS=480; B=32; N=768
def audit():
    m=Units(D).eval()
    train=make_families(4096,33,'train'); x,y,h=make_families(4096,71,'heldout')
    assert {m>>1 for m in train[2].tolist()}.isdisjoint({m>>1 for m in h.tolist()})
    assert set(reached((train[0][:,0,:7,0]>0).long()).tolist())==set(range(8))
    assert set(reached((x[:,0,:7,0]>0).long()).tolist())==set(range(8))
    assert all(torch.equal(y[:,0],y[:,j]) for j in (2,3))
    assert all(torch.equal(1-y[:,0],y[:,j]) for j in (1,4))
    # Independent slow Python oracle from the visible per-unit instructions.
    for world,expected in zip(x.tolist(),y.tolist()):
        slow=[]
        for a in world:
            node=0
            for _ in range(3):node=2*node+1+int(a[node][0]>0)
            slow.append(int(a[node][1]>0)^int(a[0][1]>0))
        assert slow==expected
    flat=x[:32].flatten(0,1)
    with torch.no_grad():
        p=m(flat,'local').reshape(32,5,2)
        assert torch.equal(p[:,0],p[:,1]) and torch.equal(p[:,0],p[:,2])
        assert torch.equal(m(flat,'sparse',cycles=2).reshape(32,5,2)[:,0],m(flat,'sparse',cycles=2).reshape(32,5,2)[:,1])
        s=m.advance(m.initial(flat),0,'sparse')
        r=m.advance(m.advance(s.clone(),1,'sparse'),2,'sparse')
        assert torch.equal(m.read(r[:,0]),m(flat,'sparse'))
        # A unit only changes at its own stage; flipping a candidate outside
        # its two-child neighborhood leaves its updated state exactly alone.
        orig=m.initial(flat); edited=orig.clone(); edited[:,14]+=3
        left=m.advance(orig,0,'sparse');right=m.advance(edited,0,'sparse')
        assert torch.equal(left[:,3:6],right[:,3:6])
        assert torch.equal(left[:,:3],orig[:,:3])
        eager=m(flat,'sparse')
    m.train(); p=m(flat,'sparse')
    assert torch.allclose(p,eager,atol=1e-6,rtol=1e-6)
    p.square().mean().backward()
    assert all(a.grad is not None and a.grad.isfinite().all() for a in m.parameters())
    return dict(audited_heldout_families=len(x),views=5*len(x),parameter_count=sum(a.numel() for a in m.parameters()),max_payload_transforms={'sparse_eval':7,'dense_eval':14},router_candidates=14,live_fp32_slot_bytes=15*16*4,exact_resume=True)
@torch.inference_mode()
def score(m,x,y,mode,cycles=3):
    m.eval()
    p=torch.cat([m(q.flatten(0,1),mode,cycles).reshape(len(q),5,2).argmax(-1) for q in x.split(64)])
    ok=p==y
    return dict(strict5=int(ok.all(-1).sum()),by_view=ok.sum(0).tolist(),both_target_flip=int(ok[:,[0,1]].all(-1).sum()),distractor_invariance=int((p[:,0]==p[:,2]).sum()),both_root_route_flip=int(ok[:,[3,4]].all(-1).sum()))
@torch.inference_mode()
def trace_routes(model,x):
    model.eval(); pass_n=0; n=0
    for packet in x.split(64):
        p=packet.flatten(0,1)
        state=model.initial(p)
        steps=[]
        for i in range(3):
            state,j=model.advance(state,i,'sparse',trace=True)
            steps.append(j)
        pick=torch.cat(steps[::-1],dim=1)
        actual=reached(pick)
        expected=reached((p[:,:7,0]>0).long())
        pass_n+=int((actual==expected).sum())
        n+=len(p)
    return {'physical_leaf_route_matches':pass_n,'cases':n}

@torch.inference_mode()
def bench(m,mode,device):
    m.eval();out={}
    for n in (1,64,256):
        x=make_families(n,910,'heldout')[0][:,0].contiguous().to(device)
        for _ in range(12):m(x,mode)
        torch.cuda.synchronize()
        wall=[]
        for _ in range(7):
            start=time.perf_counter()
            for __ in range(20):m(x,mode)
            torch.cuda.synchronize()
            wall.append((time.perf_counter()-start)*50)
        out[str(n)]={'median_batched_wall_ms_per_call':statistics.median(wall),'samples_ms':wall}
    return out
def run(progress=print):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; no run started.')
    device='cuda'; rows=[]
    torch.backends.cuda.matmul.allow_tf32=False
    x,y,_=make_families(N,58013,'heldout');x=x.cuda();y=y.cuda()
    # Candidate, dense same-neighbor blend, and local-only; equal model shape,
    # exposure and seeds. The local ablation has dormant message parameters.
    for seed in SEEDS:
        torch.manual_seed(seed)
        dataset=make_families(STEPS*B,seed+811,'train')
        train_x,train_y=dataset[0].cuda(),dataset[1].cuda()
        j=SEEDS.index(seed)
        for arm in ARMS[j:]+ARMS[:j]:
            torch.manual_seed(seed);m=Units(D).cuda()
            opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
            start=time.perf_counter()
            for a,b in zip(train_x.split(B),train_y.split(B)):
                z=m(a.flatten(0,1),arm)
                loss=F.cross_entropy(z,b.flatten())
                opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            torch.cuda.synchronize()
            train_seconds=time.perf_counter()-start
            row=dict(seed=seed,arm=arm,train_seconds=train_seconds,result=score(m,x,y,arm),
            controls={k:score(m,x,y,mode,cycle) for k,mode,cycle in (
                ('delete_messages','no_message',3),('two_cycles',arm,2))},
            inference=bench(m,arm,device))
            if arm=='sparse':
                row['controls']['reverse_selected_senders']=score(m,x,y,'reversed')
                row['route_trace']=trace_routes(m,x)
            rows.append(row)
            progress(json.dumps(dict(seed=seed,arm=arm,completed=len(rows),strict=row['result']['strict5'])))
    return dict(protocol='COG-UNIT-001',rows=rows,seeds=list(SEEDS),steps=STEPS,batch=B,heldout_families=N,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(audit(),indent=2))
