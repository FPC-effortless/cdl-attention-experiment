import copy, dataclasses, io, json, statistics, time
from pathlib import Path
import torch
from model import NativeLM
from fusion import GeoBus, FusedHH

def tensor_bytes(s):
    if torch.is_tensor(s): return s.numel()*s.element_size()
    if dataclasses.is_dataclass(s): return sum(tensor_bytes(getattr(s,f.name)) for f in dataclasses.fields(s))
    if isinstance(s,(tuple,list)): return sum(map(tensor_bytes,s))
    return 0

def timed(m, x, s=None, reps=15):
    for _ in range(3): m(x,s,carry=True)
    t=[]
    for _ in range(reps):
        a=time.perf_counter_ns();m(x,s,carry=True);t.append((time.perf_counter_ns()-a)/1e6)
    return {'median_ms':statistics.median(t),'min_ms':min(t),'repetitions':reps}

def main():
    torch.set_num_threads(1); text=Path(__file__).with_name('model.py').read_bytes(); x=torch.tensor(list(text[:512]))[None,:]; results=[]
    for seed in [17,29,43]:
        torch.manual_seed(seed); base=NativeLM('HH'); bus=GeoBus(); m=FusedHH(copy.deepcopy(base),bus).eval(); local=FusedHH(copy.deepcopy(base),copy.deepcopy(bus)).eval();local.bus.mode='local'; cross=FusedHH(copy.deepcopy(base),copy.deepcopy(bus)).eval();cross.bus.mode='cross'; base.eval()
        with torch.no_grad():
            full,s=m(x,carry=True); a,t=m(x[:,:45],carry=True); b,t=m(x[:,45:],t,carry=True); err=(full-torch.cat([a,b],1)).abs().max().item();torch.testing.assert_close(full,torch.cat([a,b],1),atol=1e-5,rtol=1e-4)
            a,t=m(x[:,:64],carry=True); stream=[]
            for j in range(64,97):
                o,t=m(x[:,j:j+1],t,carry=True);stream.append(o)
            streamerr=(full[:,64:97]-torch.cat(stream,1)).abs().max().item();torch.testing.assert_close(full[:,64:97],torch.cat(stream,1),atol=1e-5,rtol=1e-4)
            altered=x.clone(); altered[:,97:]=x[:,97:].flip(1); y=m(altered); causal=(full[:,:97]-y[:,:97]).abs().max().item();assert causal==0
            _,s32=m(x[:,:32],carry=True); mem=io.BytesIO();torch.save(s32,mem);mem.seek(0); restore=torch.load(mem,weights_only=False);resume=(m(x[:,32:64],s32)-m(x[:,32:64],restore)).abs().max().item();assert resume==0
            # Alter only source 1's committed payload; examine actual layer-0 side tensor via hook.
            def effect(model):
                bs=s32[1]; p=bs.payload.clone();p[:,1]+=0.25; new=(s32[0],dataclasses.replace(bs,payload=p)); seen=[]
                hook=model.native.core.blocks[0].register_forward_pre_hook(lambda module,args: seen.append(args[4].detach().clone()))
                y0=model(x[:,32:64],s32);y1=model(x[:,32:64],new);hook.remove();return (seen[0]-seen[1]).abs().max().item(),(y0-y1).abs().max().item()
            e,logit=effect(m);el,_=effect(local);assert e>0 and el==0
            # Disable side injection: native wrapper should reproduce native prediction.
            zero=copy.deepcopy(m);[r.weight.zero_() for r in zero.bus.readout];z=zero(x); native=base(x); identity=(z-native).abs().max().item();torch.testing.assert_close(z,native,atol=1e-5,rtol=1e-4)
            # Bounded state after 16 commits; no growing cache.
            assert tensor_bytes(s)==tensor_bytes(s32)==4004
            rec={'seed':seed,'native_params':sum(p.numel() for p in base.parameters()),'fusion_params':sum(p.numel() for p in m.parameters()),'state_bytes':tensor_bytes(s),'native_state_bytes':tensor_bytes(s[0]),'resume_max_error':err,'single_byte_max_error':streamerr,'serialized_resume_error':resume,'causal_prefix_error':causal,'deep_to_shallow_side_change':e,'local_shallow_side_change':el,'final_logit_change':logit,'disabled_bus_vs_native_error':identity}
            if seed==17:
                _,sb=base(x,carry=True);_,sc=cross(x,carry=True)
                # Ordinary cached calls (noncommit and commit separately); native prefill vs wrapper.
                _,commit=m(x[:,:31],carry=True);_,noncommit=m(x[:,:32],carry=True)
                rec['cpu_latency']={'native_prefill_512':timed(base,x,reps=5),'cross_prefill_512':timed(cross,x,reps=5),'geo_prefill_512':timed(m,x,reps=5),'native_decode':timed(base,x[:,:1],sb),'cross_decode_noncommit':timed(cross,x[:,:1],sc),'geo_decode_noncommit':timed(m,x[:,:1],noncommit),'geo_decode_commit':timed(m,x[:,:1],commit)}
        m.train();y=m(x[:,:96]);loss=torch.nn.functional.cross_entropy(y[:,32:-1].reshape(-1,256),x[:,33:96].reshape(-1));loss.backward(); norms={name:float(getattr(m.bus,name)[1].weight.grad.norm()) for name in ('publish','route','admit')};assert all(v>0 for v in norms.values());rec['deep_publisher_gradient_norms']=norms;results.append(rec);print(json.dumps(rec),flush=True)
    Path('audit_results.json').write_text(json.dumps({'device':'CPU','torch':torch.__version__,'source':'real Python source bytes; untrained engineering audit, not LM evaluation','runs':results},indent=2))
if __name__=='__main__':main()
