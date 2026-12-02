"""Measured eager CPU cost, synthetic IDs, unchanged checkpoint weights.

No optimizer updates and no scientific fit. Compare runtime, not quality.
Randomized mode order in every round. Output includes raw timings.
"""
import argparse, copy, json, platform, random, statistics, time
from pathlib import Path
import torch
from torch.nn import functional as F
from checkpoint_adapter import load_reference, convert_ffns, hidden, state_bytes, DEFAULT_CHECKPOINT

def main(checkpoint):
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True); torch.manual_seed(40040)
    original, receipt = load_reference(checkpoint)
    models = {'original':original.eval()}
    for label,mode,k in [('grouped_dense','dense',2),('all_groups','all_groups',2),('sparse2','routed',2),('sparse5','routed',5)]:
        models[label] = convert_ffns(copy.deepcopy(original),mode,k).eval()
    results = {}
    rng=random.Random(40040)
    def measure(name, funcs, tokens, training=False, repeats=31):
        for _ in range(5):
            for fn in funcs.values(): fn()
        times={key:[] for key in funcs}
        for _ in range(repeats):
            order=list(funcs);rng.shuffle(order)
            for key in order:
                start=time.perf_counter_ns();out=funcs[key]();elapsed=time.perf_counter_ns()-start
                times[key].append(elapsed/1e6)
                del out
        results[name] = dict(tokens=tokens, training=training, repeats=repeats,
            modes={key:dict(median_ms=statistics.median(vals),min_ms=min(vals),max_ms=max(vals),
                           tokens_per_second=tokens*1000/statistics.median(vals),raw_ms=vals)
                   for key,vals in times.items()})
        print(name, {k:round(v['median_ms'],4) for k,v in results[name]['modes'].items()}, flush=True)
    with torch.inference_mode():
        for n in [1,128,1024]:
            features=torch.randn(n,64)
            measure(f'ffn_forward_tokens{n}',{k:lambda m=m: m.core.blocks[0].ff(features) for k,m in models.items()},n)
        for n in [32,128,512]:
            x=torch.randint(0,50257,(1,n))
            measure(f'all_logits_prefill_tokens{n}',{k:lambda m=m:m(x) for k,m in models.items()},n)
            def serving_prefill(m):
                h, state=hidden(m,x)
                return F.linear(h[:,-1],m.core.emb.weight),state
            measure(f'serving_prefill_tokens{n}',{k:lambda m=m:serving_prefill(m) for k,m in models.items()},n)
            if n==128:
                measure('backbone_prefill_tokens128',{k:lambda m=m:hidden(m,x) for k,m in models.items()},n)
        prefix=torch.randint(0,50257,(1,128));token=torch.tensor([[50256]])
        states={k:m(prefix,carry=True)[1] for k,m in models.items()}
        measure('full_decode_one_token_after128',
                {k:lambda m=m,s=states[k]:m(token,state=s,carry=True) for k,m in models.items()},1,repeats=61)
        state_report={k:state_bytes(s) for k,s in states.items()}
        hh=torch.randn(1,64)
        measure('vocabulary_projection_one_token',{'shared_head':lambda:F.linear(hh,original.core.emb.weight)},1,repeats=61)
    # Time actual autograd, but deliberately do not train/update checkpoint weights.
    features=torch.randn(128,64,requires_grad=True)
    def ffn_backward(m):
        m.core.blocks[0].ff.zero_grad(set_to_none=True)
        features.grad=None
        y=m.core.blocks[0].ff(features);y.square().mean().backward()
    measure('ffn_forward_backward_tokens128',{k:lambda m=m:ffn_backward(m) for k,m in models.items()},128,True)
    x=torch.randint(0,50257,(2,32));targets=torch.randint(0,50257,(2,32))
    for m in models.values():m.train()
    def full_backward(m):
        m.zero_grad(set_to_none=True)
        logits=m(x);F.cross_entropy(logits.flatten(0,1),targets.flatten()).backward()
    measure('full_forward_backward_batch2_tokens32',{k:lambda m=m:full_backward(m) for k,m in models.items()},64,True,repeats=21)
    try: cpu=next(line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name'))
    except (OSError,StopIteration): cpu=platform.processor()
    result=dict(engineering_only=True, scientific_fits=0, optimizer_updates=0,
        checkpoint=receipt, torch=str(torch.__version__),cpu=cpu,platform=platform.platform(),
        threads=torch.get_num_threads(),dtype='float32',device='cpu',compile=False,
        quality_evaluation=False, synthetic_ids=True, state_after_prefill128=state_report,benchmarks=results,
        limits=['Single shared CPU host; no GPU/kernel/quantization/serving-concurrency validation.',
                'Forward/backward timings exclude optimizer update and data loading.',
                'Timing scalar operation counts do not establish language quality.',
                'All model weights remain allocated; gradients are dense tensors.',
                'All modes hold separate model objects during the experiment; no whole-process memory comparison.'])
    Path(__file__).with_name('cpu_benchmark.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,default=DEFAULT_CHECKPOINT)
    main(p.parse_args().checkpoint)
