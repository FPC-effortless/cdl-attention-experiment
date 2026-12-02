"""CUDA correctness gate before any scientific optimizer updates."""
import argparse,json,os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import torch
from model import load_reference,extend,hidden,leaves

def main(a):
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(44042)
    base,receipt=load_reference(a.checkpoint)
    candidate=extend(base,'pairs',seed=41040)
    for layer in candidate.core.blocks:layer.comparison.projection=a.pair_projection
    base=base.to('cuda').eval();candidate=candidate.to('cuda').eval()
    x=torch.randint(0,50257,(1,65),device='cuda')
    with torch.inference_mode():
        ref,rs=base(x,carry=True);out,st=candidate(x,carry=True)
        zero_error=float((ref-out).abs().max())
        state_error=max(float((u-v).abs().max()) for u,v in zip(leaves(rs),leaves(st)))
        assert zero_error<3e-4 and state_error<3e-5,(zero_error,state_error)
    with torch.no_grad():
        for layer in candidate.core.blocks:
            layer.comparison.read_out.weight.normal_(0,.005)
            layer.comparison.relation_out.weight.normal_(0,.005)
    with torch.inference_mode():
        full,fs=candidate(x,carry=True)
        p,s=candidate(x[:,:32],carry=True);q,t=candidate(x[:,32:],state=s,carry=True)
        stream_error=float((full-torch.cat((p,q),1)).abs().max())
        changed=x.clone();changed[:,33:]=(changed[:,33:]+731)%50257
        causal_error=float((candidate(changed)[:,:33]-full[:,:33]).abs().max())
        assert stream_error<5e-4 and causal_error<5e-5,(stream_error,causal_error)
    candidate.train();candidate.zero_grad(set_to_none=True)
    features,_=hidden(candidate,x);(features*torch.randn_like(features)).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in candidate.parameters() if p.grad is not None)
    query_gradient_norms=[float(l.comparison.assoc_query.weight.grad.norm()) for l in candidate.core.blocks]
    assert all(v>0 for v in query_gradient_norms)
    result={'passed':True,'optimizer_updates':0,'source_checkpoint':receipt,'torch':str(torch.__version__),
        'device':torch.cuda.get_device_name(),'pair_projection':a.pair_projection,
        'zero_endpoint_logit_error':zero_error,'zero_endpoint_state_error':state_error,
        'opened_head_stream_error':stream_error,'opened_head_causal_error':causal_error,
        'opened_head_query_gradient_norms':query_gradient_norms,
        'max_memory_allocated_bytes':torch.cuda.max_memory_allocated()}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--pair-projection',default='factorized',choices=['factorized','concatenated'])
    main(p.parse_args())
