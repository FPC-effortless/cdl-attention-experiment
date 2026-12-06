import sys,time,json,statistics,platform
from pathlib import Path
from dataclasses import is_dataclass,fields
import torch
from torch.nn import functional as F
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'cog_geo_fusion_002'))
from train import build,count

def size(s):
    if torch.is_tensor(s): return s.numel()*s.element_size()
    if is_dataclass(s): return sum(size(getattr(s,f.name)) for f in fields(s))
    if isinstance(s,(list,tuple)): return sum(map(size,s))
    return 0

def run():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    source=(root.parent/'cog_geo_fusion_002'/'model.py').read_bytes(); length=512; batch=1
    modes=[('native',32),('local',32),('cross',32),('geo',32),('geo',256),('transformer',32)]
    rows=[]
    for seed in [17,29,43]:
        for mode,block in modes:
            torch.manual_seed(seed);m=build(mode,block);opt=torch.optim.AdamW(m.parameters(),lr=3e-4);m.train();ts=[];saved=[]
            for i in range(3):
                start=(seed*31+i*1031)%(len(source)-(length+1)*batch);v=torch.tensor(list(source[start:start+(length+1)*batch]),dtype=torch.long).reshape(batch,length+1)
                n=[0]
                def pack(t):
                    n[0]+=t.numel()*t.element_size();return t
                opt.zero_grad(set_to_none=True);t0=time.perf_counter()
                with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
                    y=m(v[:,:-1]);loss=F.cross_entropy(y.flatten(0,1),v[:,1:].flatten());t1=time.perf_counter();loss.backward();t2=time.perf_counter()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();t3=time.perf_counter()
                if i>=1:ts.append([1000*(t1-t0),1000*(t2-t1),1000*(t3-t0)]);saved.append(n[0])
            m.eval();states={}
            with torch.inference_mode():
                for n in [128,512,1024]:
                    v=torch.tensor(list(source[:n]),dtype=torch.long)[None];_,s=m(v,carry=True);states[str(n)]=size(s)
            row={'seed':seed,'mode':mode,'block':block,'parameters':count(m),'forward_ms':statistics.median(t[0] for t in ts),'backward_ms':statistics.median(t[1] for t in ts),'step_ms':statistics.median(t[2] for t in ts),'bytes_per_second':batch*length/(statistics.median(t[2] for t in ts)/1000),'autograd_saved_logical_bytes_sum':statistics.median(saved),'state_tensor_bytes':states};rows.append(row);print(json.dumps(row),flush=True)
    (root/'results.json').write_text(json.dumps({'scope':'CPU engineering optimizer step timing on native source bytes; 1 warmup + 2 measured per model seed; not learning/convergence experiment','torch':torch.__version__,'platform':platform.platform(),'threads':1,'batch':batch,'length':length,'rows':rows},indent=2))
if __name__=='__main__':run()
