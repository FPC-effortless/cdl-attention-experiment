"""Matched single-session CPU decoding and recurrent state size for the finalist."""
import json,time,statistics
import torch
import confirm as c
import sweep as s
def nbytes(x):
    if isinstance(x,torch.Tensor):return x.numel()*x.element_size()
    return sum(nbytes(y) for y in x) if isinstance(x,(list,tuple)) else 0
@torch.inference_mode()
def test(m):
    m.eval()
    w=s.old.split(9743)[1][1][0]
    prompt=s.render(w,1,s.NAMES,s.FAMILIES[1],2,__import__("numpy").random.default_rng(8))[0][0]
    x=s.old.ids([prompt]);full=m(x);chunks=[]
    _,base=m(x[:,:16],carry=True)
    cpu=[];elapsed=[];sizes=[]
    for repeat in range(6):
        state=base;z=[];t=time.perf_counter();t0=time.thread_time()
        for j in range(16,x.size(1)):
            out,state=m(x[:,j:j+1],state=state,carry=True);z.append(out)
        dt=time.thread_time()-t0;wall=time.perf_counter()-t
        if repeat:cpu.append(dt/(x.size(1)-16));elapsed.append(wall/(x.size(1)-16))
        sizes.append(nbytes(state))
    z=torch.cat(z,1);err=(z-full[:,16:]).abs().max().item()
    assert err<.004 and torch.equal(z.argmax(-1),full[:,16:].argmax(-1))
    return dict(parameters=sum(p.numel() for p in m.parameters()),parameter_bytes=sum(p.numel()*p.element_size() for p in m.parameters()),state_bytes=sizes[0],max_error=err,
                cpu_ms_per_byte=statistics.median(cpu)*1000,wall_ms_per_byte=statistics.median(elapsed)*1000,steps=x.size(1)-16)
if __name__=="__main__":
    torch.set_num_threads(1);winner=json.loads((s.ROOT/"decision.json").read_text())["best"]
    (s.ROOT/"serving.json").write_text(json.dumps({k:test(c.load(k,9743)[0]) for k in ("parent",winner)},indent=2))
