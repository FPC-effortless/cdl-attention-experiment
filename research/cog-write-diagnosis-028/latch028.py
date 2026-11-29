"""Read the actual comparator trace at the last source byte and at the revision digit."""
from audit028 import *
@torch.inference_mode()
def run(seed):
    m=get_model(seed,'aux00');l=m.parent.core.blocks[0];d,pairs,_=fresh()
    arr=[]
    for j in range(0,len(d),8):
        rows=[];loads=[];samples=[];digits=[]
        for n,(w,ns) in enumerate(d[j:j+8],j):
            for src in (0,1):
                g=make_rows(w,ns,pairs[n],src,'match','far')
                for a in (0,4):
                    t,y=g[a];rows.append((t,y))
                    at=t.index(pairs[n][src]+':');loads.append(t.index('Rule: ')+9);samples.append(at+3);digits.append(t.index(':',at+5)+1)
        def force(pos):
            def apply(mod,args,z):
                ans=torch.full_like(z,-24.);ans[torch.arange(len(z)),pos]=24.;return ans
            return apply
        hooks=[l.load_key.register_forward_hook(force(loads)),l.sample_match.register_forward_hook(force(samples))]
        original=circuit.scan;captured=[]
        def trace(z,a,state=None):
            seq,last=original(z,a,state)
            if z.size(-1)==1:captured.append(seq.squeeze(-1))
            return seq,last
        try:
            circuit.scan=trace;s.old.forward(m,rows)
        finally:
            circuit.scan=original
            for hook in hooks:hook.remove()
        assert len(captured)==1
        ii=torch.arange(len(rows));trace=captured[0]
        arr.extend(torch.stack([trace[ii,samples],trace[ii,digits],torch.tensor(digits)-torch.tensor(samples)],1).tolist())
    (ROOT/f'latch-{seed}.json').write_text(json.dumps(arr,separators=(',',':')))
if __name__=='__main__':
    torch.set_num_threads(1)
    with ProcessPoolExecutor(2) as ex:list(ex.map(run,SEEDS))
