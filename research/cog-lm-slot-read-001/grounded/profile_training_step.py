"""Run on the existing CUDA allocation: real-batch engineering profile only."""
import argparse, csv, json, statistics, time
from pathlib import Path
import torch
from torch.nn import functional as F
import foundation as f
import grounded_train as g
import tri_parent as tri

def counts(m, B, T):
    # FLOPs convention: multiply-add counts as two. Norms, biases, activations,
    # softmax, gradients/optimizer/scan/solve and non-arithmetic work excluded.
    linears=sum(2*B*T*q.in_features*q.out_features for q in m.modules() if isinstance(q,torch.nn.Linear))
    # The local keyhead/valhead get evaluated even when an all-attention stack
    # never consumes them; count them in forward but do not assume backward FLOPs.
    logits=2*B*T*m.emb.num_embeddings*m.emb.embedding_dim
    n_attention=sum(isinstance(x,tri.MHA) for x in m.blocks)
    d=m.emb.embedding_dim
    n_native=sum(isinstance(x,tri.Native) for x in m.blocks)
    # Each native delta chunk launches six full dense batched products:
    # K K^T, K M, Q M, Q K^T, (Q K^T)U, K^T U.
    delta=n_native*sum(2*B*(2*c*c*tri.ADDR+3*c*tri.ADDR*tri.PAYLOAD+c*c*tri.PAYLOAD)
                       for c in [min(32,T-i) for i in range(0,T,32)])
    attn_tri=4*B*d*n_attention*T*(T+1)//2
    attn_dense=4*B*d*n_attention*T*T
    return dict(total_trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
                tied_embedding_parameters=m.emb.weight.numel(),linear_forward=linears,
                tied_logits_forward=logits,native_delta_products_forward=delta,
                attention_matmuls_causal_forward=attn_tri,attention_matmuls_full_square_forward=attn_dense)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--wiki',type=Path)
    p.add_argument('--parents',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--static',action='store_true')
    a=p.parse_args()
    r={}
    if not a.static:
        assert torch.cuda.is_available()
        assert g.sha(a.wiki)=='3347bf23ce03e788044f237434fc41af369734532c64a8cc9186a2d62681c273'
        pool=[(k,v) for k,v in f.docs(a.wiki) if len(v)>768]
        torch.set_float32_matmul_precision('high')
        r['runtime']=dict(device=torch.cuda.get_device_name(),pytorch=torch.__version__,
                          cuda=torch.version.cuda,math_precision=torch.get_float32_matmul_precision(),
                          precision='FP32 tensors, CUDA matmul high; no autocast')
    for arm,pattern in [('cog','H'),('attention','A')]:
        m=tri.build('17m',pattern*12,9301)
        info={str(T):counts(m,8,T) for T in (512,768)}
        if not a.static:
            from whole_passages import PINS
            ck=a.parents/(arm+'-2400.pt')
            assert g.sha(ck)==PINS[arm]
            state=torch.load(ck,map_location='cpu',weights_only=True)
            m.load_state_dict(state['model'],strict=True);m.cuda().train()
            optim=torch.optim.AdamW(m.parameters(),lr=4e-5,fused=True)
            optim.load_state_dict(state['optimizer']); del state
            for T in (512,768):
                x=g.enc([raw[:T+1] for _,raw in pool[:8]],'cuda')
                # Work on local throwaway state; never save mutated weights/optimizer.
                def run():
                    optim.zero_grad(set_to_none=True)
                    with torch.profiler.record_function('audit_forward'):
                        v=m(x[:,:-1]); loss=F.cross_entropy(v.flatten(0,1),x[:,1:].reshape(-1))
                    with torch.profiler.record_function('audit_backward'):
                        loss.backward()
                    with torch.profiler.record_function('audit_optimizer'):
                        torch.nn.utils.clip_grad_norm_(m.parameters(),1)
                        optim.step()
                for _ in range(4): run()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                secs=[]
                for _ in range(9):
                    t=time.monotonic();run();torch.cuda.synchronize();secs.append(time.monotonic()-t)
                peak=torch.cuda.max_memory_allocated()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],with_flops=True,record_shapes=True) as prof:
                    run()
                with a.out.with_name(f'{arm}-{T}-ops.csv').open('w') as h:
                    writer=csv.writer(h);writer.writerow(['op','count','profiler_flops','self_device_us'])
                    for e in prof.key_averages():
                        writer.writerow([e.key,e.count,e.flops,e.self_device_time_total])
                info[str(T)].update(wall_step_seconds=secs,median_seconds=statistics.median(secs),
                                    peak_allocated_bytes=peak,byte_targets_per_step=8*T)
        r[arm]=info
        del m
        if not a.static: del optim
    a.out.write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
