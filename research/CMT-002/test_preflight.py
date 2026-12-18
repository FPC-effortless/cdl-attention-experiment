"""Prospective engineering checks; no quality datasets or scientific fitting."""
import dataclasses, io, json, math, os, sys, time, tempfile
import torch
import torch.nn.functional as F
from model import Cell,Config,Transformer,export_carry,import_carry,state_payload

torch.set_num_threads(2)
torch.manual_seed(17)
TESTS={}
def run(name,fn):
    start=time.monotonic()
    result=fn()
    TESTS[name]={"passed":True,"seconds":round(time.monotonic()-start,4),**(result or {})}
    print(json.dumps({"test":name,**TESTS[name]}),flush=True)

def close(x,y,atol=1e-10,rtol=1e-8):
    if not torch.allclose(x,y,atol=atol,rtol=rtol):
        raise AssertionError(f"mismatch max abs {(x-y).abs().max().item()}")
    return float((x-y).abs().max())

def cell_test():
    k=torch.randn(2,2,16,4,dtype=torch.float64);v=torch.randn_like(k)
    u=F.normalize(torch.randn(2,4,dtype=k.dtype),dim=-1)
    a,b,c=[Cell.from_block(k[:,:,lo:hi],v[:,:,lo:hi],u,lo,"contrast") for lo,hi in [(0,3),(3,9),(9,16)]]
    direct=Cell.from_block(k,v,u,0,"contrast")
    l=a.merge(b,u).merge(c,u);r=a.merge(b.merge(c,u),u)
    err=max(close(getattr(s,f),getattr(direct,f)) for s in (l,r) for f in ("mk","mv","var","ck","cv"))
    q=Cell.from_block(k[:,:,:2],v[:,:,:2],u,0,"contrast")
    pk,pv,m=q.poles(1e-6)
    idx=((k[:,:,:2]*u[None,:,None]).sum(-1)).argsort(2)[...,None].expand(-1,-1,-1,k.shape[-1])
    close(pk,k[:,:,:2].gather(2,idx));close(pv,v[:,:,:2].gather(2,idx));assert m==(0.,0.)
    # Exact agreement with vanilla softmax for a two-observation cell.
    query=torch.randn(2,2,3,4,dtype=k.dtype)
    raw=F.scaled_dot_product_attention(query,k[:,:,:2],v[:,:,:2])
    poles=F.scaled_dot_product_attention(query,pk,pv)
    return {"pooled_error":err,"pair_attention_error":close(raw,poles)}

def gradients():
    dtype=torch.float64
    k=torch.randn(1,2,6,4,dtype=dtype,requires_grad=True)
    v=torch.randn_like(k,requires_grad=True)
    u=F.normalize(torch.randn(2,4,dtype=dtype),dim=-1)
    def fn(k,v):
        a=Cell.from_block(k[:,:,:3],v[:,:,:3],u,0,"contrast")
        b=Cell.from_block(k[:,:,3:],v[:,:,3:],u,3,"contrast")
        p,z,_=a.merge(b,u).poles(1e-6)
        return p,z
    assert torch.autograd.gradcheck(fn,(k,v),eps=1e-6,atol=1e-5,rtol=1e-4)
    for mag in [0.,1e-9,1e-7,1e-5]:
        k=(torch.ones(1,2,4,4)*2+mag*torch.randn(1,2,4,4)).requires_grad_()
        v=torch.randn_like(k,requires_grad=True)
        c=Cell.from_block(k,v,u,0,"contrast")
        p,z,_=c.poles(1e-6);(p.square().sum()+z.square().sum()).backward()
        assert torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()
    return {"gradcheck":True,"zero_and_near_zero_finite":True}

def tiny(mode="contrast",**kwargs):
    c=Config(**{"width":24,"layers":2,"q_heads":4,"kv_heads":2,"ff":40,"block":4,"recent_blocks":2,"max_cells":3,"mode":mode,**kwargs})
    torch.manual_seed(17)
    return Transformer(c).double()
TOKENS=torch.tensor([list(b"Two dates appear in the documents. Read the date again and preserve the distinction.")[:64],list(b"Two sources report different dates; a later document may supersede an earlier one.")[:64]],dtype=torch.long)

def vanilla_parity():
    a=tiny();b=tiny("full")
    assert a.parameters_count()==b.parameters_count()
    # Same parameter initialization and axes, no archive before position 8 is read.
    for p,q in zip(a.parameters(),b.parameters()):assert torch.equal(p,q)
    x=TOKENS[:,:8]
    ya=a(x);yb=b(x)
    err=close(ya,yb)
    ya.square().mean().backward();yb.square().mean().backward()
    grad=max(close(p.grad,q.grad,atol=1e-11,rtol=1e-7) for p,q in zip(a.parameters(),b.parameters()))
    return {"logit_max_abs":err,"gradient_max_abs":grad}

def stream_and_gradient():
    a=tiny();b=tiny()
    x=TOKENS
    ya,state=a(x,return_state=True)
    chunks=[];s=None
    for part in (x[:,:3],x[:,3:13],x[:,13:35],x[:,35:]):
        z,s=b(part,s,return_state=True);chunks.append(z)
    yb=torch.cat(chunks,1)
    err=close(ya,yb)
    for s in state:
        assert len(s.cells)<=3 and s.pos-s.raw_start<8
        assert sum(c.n for c in s.cells)+s.k.shape[2]==x.shape[1]
    assert state[0].cells[0].n>4  # exercise actual merge
    # Gradient comparison including all merges and cross-block graph, no detached carry.
    ya.square().mean().backward();yb.square().mean().backward()
    gerr=max(close(p.grad,q.grad,atol=2e-11,rtol=2e-7) for p,q in zip(a.parameters(),b.parameters()))
    with torch.no_grad():
        changed=x.clone();changed[:,37:]=(changed[:,37:]+57)%256
        yc=a(changed)
        causality=close(ya[:,:37],yc[:,:37])
    return {"logit_max_abs":err,"gradient_max_abs":gerr,"causal_prefix_error":causality,"old_cell_sizes":[c.n for c in state[0].cells]}

def session_restore():
    a=tiny().eval()
    with torch.inference_mode():
        _,state=a(TOKENS[:,:31],return_state=True)
        expected,s1=a(TOKENS[:,31:],state,return_state=True)
        data=export_carry(a,state)
        f=io.BytesIO();torch.save(data,f);f.seek(0)
        b=tiny().eval();s2=import_carry(b,torch.load(f,weights_only=True))
        actual,s2=b(TOKENS[:,31:],s2,return_state=True)
        assert torch.equal(expected,actual)
        assert state_payload(s1)==state_payload(s2)
        try:import_carry(tiny("mean"),data)
        except ValueError:pass
        else:raise AssertionError("mode mismatch")
        bad=dict(data);bad["layers"]=[dict(x) for x in data["layers"]];bad["layers"][0]["raw_start"]+=1
        try:import_carry(a,bad)
        except ValueError:pass
        else:raise AssertionError("bad carry cursor")
    return {"bitwise":True,"physical_tensor_bytes":state_payload(s1)}

def restart_optimizer():
    def update(m,o,x):
        o.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(x[:,:-1]).flatten(0,1),x[:,1:].flatten())
        loss.backward();o.step()
        return loss.detach()
    a=tiny();o=torch.optim.AdamW(a.parameters(),lr=.001,foreach=False)
    update(a,o,TOKENS[:,:32])
    f=io.BytesIO();torch.save({"model":a.state_dict(),"optimizer":o.state_dict(),"rng":torch.random.get_rng_state(),"step":1},f)
    expected=update(a,o,TOKENS[:,32:])
    b=tiny();ob=torch.optim.AdamW(b.parameters(),lr=.001,foreach=False)
    f.seek(0);d=torch.load(f,weights_only=True)
    b.load_state_dict(d["model"]);ob.load_state_dict(d["optimizer"]);torch.random.set_rng_state(d["rng"])
    actual=update(b,ob,TOKENS[:,32:])
    assert torch.equal(expected,actual)
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    for (pa,sa),(pb,sb) in zip(o.state.items(),ob.state.items()):
        assert sa.keys()==sb.keys() and all(torch.equal(sa[k],sb[k]) for k in sa)
    return {"bitwise_model_optimizer_and_loss":True,"illustrative_fixture_only":True}

def bounded_storage():
    a=tiny();b=tiny("mean");c=tiny("local")
    rawbytes=[]
    with torch.inference_mode():
        for m in (a,b,c):
            s=None
            for _ in range(32):
                _,s=m(TOKENS[:,:8],s,return_state=True)
                assert all(t.pos-t.raw_start<=8 and len(t.cells)<=3 for t in s)
                if m.c.mode in ("mean","contrast"):
                    assert all(sum(x.n for x in t.cells)+t.k.shape[2]==t.pos for t in s)
            rawbytes.append(state_payload(s))
    assert all(value > 0 for value in rawbytes)
    return {
        "contrast_bytes": rawbytes[0],
        "mean_bytes": rawbytes[1],
        "local_bytes": rawbytes[2],
        "positions": 256,
        "measured_order_descending": sorted(
            [("contrast", rawbytes[0]), ("mean", rawbytes[1]), ("local", rawbytes[2])],
            key=lambda item: item[1], reverse=True
        ),
        "note": "Record actual backing bytes; do not assume a strict ordering before measurement."
    }

def long_moments():
    # 32768 positions of numerical fixtures, not learned retrieval or quality.
    g=torch.Generator().manual_seed(11)
    k=torch.randn(1,2,32768,8,generator=g);v=torch.randn(1,2,32768,8,generator=g)
    u=F.normalize(torch.randn(2,8,generator=g),dim=-1)
    cells=[]
    for i in range(0,k.shape[2],64):
        cells.append(Cell.from_block(k[:,:,i:i+64],v[:,:,i:i+64],u,i,"contrast"))
        if len(cells)>128:
            j=min(range(len(cells)-1),key=lambda i:(cells[i].n+cells[i+1].n,i))
            cells[j:j+2]=[cells[j].merge(cells[j+1],u)]
    err=0.
    for c in cells:
        d=Cell.from_block(k[:,:,c.start:c.end].double(),v[:,:,c.start:c.end].double(),u.double(),c.start,"contrast")
        err=max(err,*(float((getattr(c,f).double()-getattr(d,f)).abs().max()) for f in ("mk","mv","var","ck","cv")))
    assert len(cells)==128 and sum(c.n for c in cells)==32768 and err<2e-6
    return {"max_abs_vs_float64":err,"cells":128,"positions":32768}

def full_size():
    torch.manual_seed(17);m=Transformer(Config())
    assert m.parameters_count()==17212800
    # One bounded optimizer update using a non-benchmark deterministic byte fixture.
    x=torch.tensor([list(b"Engineering fixture only; cache and gradient behavior, not model quality. "*9)[:576]],dtype=torch.long)
    o=torch.optim.AdamW(m.parameters(),lr=1e-4,foreach=False)
    y,s=m(x,return_state=True)
    assert all(len(t.cells)>=1 for t in s)
    loss=F.cross_entropy(y[:,:-1].flatten(0,1),x[:,1:].flatten());loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    o.step()
    return {"parameters":m.parameters_count(),"positions":x.shape[1],"optimizer_steps":1,"fixture_only":True,"cells_per_layer":len(s[0].cells)}

def main():
    for name,fn in [("moment_and_two_pole_oracle",cell_test),("finite_and_correct_gradients",gradients),
                    ("precompression_full_attention_parity",vanilla_parity),("chunking_gradient_and_causality",stream_and_gradient),
                    ("identity_bound_cache_and_restore",session_restore),("optimizer_restart",restart_optimizer),
                    ("actual_retained_backing",bounded_storage),("long_fp32_merge_oracle",long_moments),("17m_training_smoke",full_size)]:
        run(name,fn)
    receipt={"scope":"engineering only; initialized/illustrative fixtures, no scientific fit or throughput claim",
             "torch":torch.__version__,"python":sys.version,"tests":TESTS,"status":"PASS"}
    with open(os.environ.get("CMT_RECEIPT","PREFLIGHT.json"),"w") as f:json.dump(receipt,f,indent=2)
    print("CMT-002 ENGINEERING PASS",flush=True)
if __name__=="__main__":main()
