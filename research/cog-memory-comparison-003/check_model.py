"""Checkpoint engineering checks before any learned-comparison quality claim."""
import argparse,copy,hashlib,json
from pathlib import Path
import torch
from model import HERE,load_reference,DEFAULT_CHECKPOINT,build_variants,hidden,state_bytes,leaves

def diff(a,b):
    return max(float((x-y).abs().max()) for x,y in zip(leaves(a),leaves(b)))

def main(checkpoint):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(44040)
    base,receipt=load_reference(checkpoint);base.eval();models=build_variants(base)
    x=torch.randint(0,50257,(1,137));rows={}
    with torch.inference_mode():
        ref,refstate=base(x,carry=True)
        for name,m in models.items():
            m.eval();logits,st=m(x,carry=True)
            err=float((logits-ref).abs().max());se=diff(st,refstate)
            assert err<8e-5 and se<3e-5,(name,err,se)
            rows[name]={'parameters':sum(p.numel() for p in m.parameters()),
                'zero_endpoint_logit_max_error':err,'zero_endpoint_state_max_error':se,
                'state':state_bytes(st)}
    # Nonzero heads make a streaming/causality test exercise the new computation.
    with torch.no_grad():
        for name,m in models.items():
            if name in ('original','wider'):continue
            for layer in m.core.blocks:
                if layer.comparison is None:layer.joint_out.weight.normal_(0,.005)
                else:
                    layer.comparison.read_out.weight.normal_(0,.005)
                    if layer.comparison.relation_out is not None:layer.comparison.relation_out.weight.normal_(0,.005)
    with torch.inference_mode():
        for name,m in models.items():
            ref,refstate=m(x,carry=True);parts=[];state=None;start=0
            for n in [1,31,32,64,9]:
                z,state=m(x[:,start:start+n],state,True);parts.append(z);start+=n
            err=float((torch.cat(parts,1)-ref).abs().max());se=diff(state,refstate)
            altered=x.clone();altered[:,65:]=(altered[:,65:]+731)%50257
            causal=float((m(altered)[:,:65]-ref[:,:65]).abs().max())
            assert err<3e-4 and se<3e-5 and causal<2e-5,(name,err,se,causal)
            rows[name].update(opened_head_stream_error=err,opened_head_state_error=se,causal_error=causal)
    # Fresh zero endpoint: source-backbone gradients and initially available paths.
    models=build_variants(base);reference_grads=None
    upstream=torch.randn(1,17,64)
    for name,m in models.items():
        m.train();m.zero_grad(set_to_none=True)
        out,_=hidden(m,x[:,:17]);(out*upstream).sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        grads={n.replace('.base.','.'):p.grad for n,p in m.named_parameters() if p.grad is not None}
        if name=='original':reference_grads=grads
        elif name!='wider':
            worst=0.
            for key,value in reference_grads.items():
                torch.testing.assert_close(grads[key],value,rtol=2e-3,atol=8e-4,msg=name+':'+key)
                worst=max(worst,float((grads[key]-value).abs().max()))
            rows[name]['source_gradient_max_error']=worst
            paths={n:float(p.grad.norm()) for n,p in m.named_parameters() if p.grad is not None and
                   ('.comparison.' in n or '.joint_out.' in n)}
            assert any(v>0 for k,v in paths.items() if 'read_out' in k or 'relation_out' in k or 'joint_out' in k),name
            rows[name]['new_path_gradient_norms_at_zero_endpoint']=paths
    report={'passed':True,'engineering_only':True,'optimizer_updates':0,'checkpoint':receipt,
        'torch':str(torch.__version__),'fixture':'deterministic token IDs; not a language evaluation','models':rows}
    (HERE/'model_checks.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,default=DEFAULT_CHECKPOINT)
    main(p.parse_args().checkpoint)
