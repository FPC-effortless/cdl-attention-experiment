"""Logical state size and untrained full-canvas decode timing; no quality claims."""
import json,time,statistics
import torch
from pixel_model import ARMS,match_parameters,caption_ids

def nbytes(x):
    if isinstance(x,torch.Tensor):return x.numel()*x.element_size()
    if isinstance(x,(list,tuple)):return sum(nbytes(v) for v in x)
    if isinstance(x,dict):return sum(nbytes(v) for v in x.values())
    return 0

def main():
    torch.set_num_threads(1); torch.manual_seed(127); c=torch.tensor([caption_ids('a red sword')]); rows=[]
    for arm in ARMS:
        m,ff,n=match_parameters(arm);m.eval()
        with torch.inference_mode():
            cond=m.encode_caption(c); x=torch.full((1,1),4096,dtype=torch.long); s=None
            for _ in range(256):
                z,s=m(x,cond=cond,state=s,carry=True);x=z[:,-1].argmax(-1,keepdim=True)
            state=nbytes(s)+nbytes(cond);ts=[]
            for rep in range(3):
                gen=torch.Generator().manual_seed(127+rep);a=time.perf_counter();image=m.generate(c,generator=gen);ts.append((time.perf_counter()-a)*1000)
                assert image.shape==(1,16,16) and image.min()>=0 and image.max()<4096
        rows.append({'arm':arm,'logical_carried_bytes_including_caption':state,'decode_ms':ts,'median_ms':statistics.median(ts),'scope':'random-init model; full sampled 16x16 canvas; CPU one thread; no quality equivalence'});print(rows[-1],flush=True)
    open('state_probe.json','w').write(json.dumps(rows,indent=2))
if __name__=='__main__':main()
