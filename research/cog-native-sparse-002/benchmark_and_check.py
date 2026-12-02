"""Separate equivalence checks and matched runtime probes; no optimization steps."""
import argparse,copy,json,platform,random,statistics,time
from pathlib import Path
import torch
from torch.nn import functional as F
from variants import HERE, load_reference, DEFAULT_CHECKPOINT, state_bytes, leaves, hidden
from dispatch import OptimizedGroupedCogFFN
from state_compaction import compact_state
from serving import advance

def build(base, k, dispatch):
    model=copy.deepcopy(base)
    for i,block in enumerate(model.core.blocks):
        block.ff=OptimizedGroupedCogFFN.from_sequential(block.ff,groups=10,mode='routed',
            active_groups=k,router_seed=40040+i,dispatch=dispatch)
    return model

def main(checkpoint):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.manual_seed(40042)
    base,receipt=load_reference(checkpoint);base.eval()
    models={'original':base}
    for k in [2,5]:
        for dispatch in ['reference','singleton_bmm','singleton_linear']:
            models[f'{dispatch}_k{k}']=build(base,k,dispatch).eval()
    validation={};benchmarks={};rng=random.Random(40042)
    with torch.inference_mode():
        x=torch.randint(0,50257,(1,192))
        # Check serving boundary against original model output.
        expected,expected_state=base(x[:,:128],carry=True)
        actual,actual_state=advance(base,x[:,:128])
        torch.testing.assert_close(actual,expected[:,-1],rtol=1e-5,atol=2e-5)
        assert all(torch.equal(a,b) for a,b in zip(leaves(actual_state),leaves(expected_state)))
        validation['serving_boundary']={'last_logit_max_error':float((actual-expected[:,-1]).abs().max()),
            'state_values_equal':True,'before':state_bytes(expected_state),'after':state_bytes(actual_state)}
        references={}
        for name,model in models.items():
            if name=='original':continue
            _,state=advance(model,x[:,:128]);out=[]
            for token in x[:,128:].split(1,1):
                logits,state=advance(model,token,state);out.append(logits)
            logits=torch.stack(out,1)
            k=int(name[-1])
            if name.startswith('reference'):references[k]=(logits,state)
            target,target_state=references[k]
            err=float((logits-target).abs().max())
            se=max(float((a-b).abs().max()) for a,b in zip(leaves(state),leaves(target_state)))
            assert err<3e-4 and se<3e-5,(name,err,se)
            validation[name]={'decode_steps':64,'max_logit_error':err,'max_state_error':se}
    print('Full-model parity checks passed',flush=True)
    def measure(name,funcs,tokens,repeats=41,unit='tokens'):
        for _ in range(7):
            for f in funcs.values():f()
        times={k:[] for k in funcs}
        for _ in range(repeats):
            order=list(funcs);rng.shuffle(order)
            for k in order:
                start=time.perf_counter_ns();value=funcs[k]();elapsed=time.perf_counter_ns()-start
                times[k].append(elapsed/1e6);del value
        benchmarks[name]={'units_per_call':tokens,'throughput_unit':unit,'repeats':repeats,
            'modes':{k:{'median_ms':statistics.median(v),
            'raw_ms':v,f'{unit}_per_second':1000*tokens/statistics.median(v)} for k,v in times.items()}}
        print(name,{k:round(v['median_ms'],4) for k,v in benchmarks[name]['modes'].items()},flush=True)
    with torch.inference_mode():
        z=torch.randn(1,64)
        measure('ffn_singleton',{k:lambda m=m:m.core.blocks[0].ff(z) for k,m in models.items()},1,repeats=101)
        prefix=torch.randint(0,50257,(1,128));token=torch.tensor([[50256]])
        states={k:advance(m,prefix)[1] for k,m in models.items()}
        measure('decode_batch1_compacted',{k:lambda m=m,s=states[k]:advance(m,token,s) for k,m in models.items()},1,repeats=81)
        batch_prefix=prefix.expand(8,-1);batch_token=token.expand(8,-1)
        batch_states={k:advance(models[k],batch_prefix)[1] for k in ['original','reference_k2','singleton_linear_k2']}
        measure('decode_batch8_compacted',{k:lambda k=k:advance(models[k],batch_token,batch_states[k]) for k in batch_states},8)
        for n in [128,512]:
            prompt=torch.randint(0,50257,(1,n))
            subset=['original','reference_k2','singleton_bmm_k2','singleton_linear_k2']
            measure(f'serving_prefill{n}_compacted',{k:lambda m=models[k]:advance(m,prompt) for k in subset},n)
        _,raw_state=advance(base,prefix,compact=False)
        measure('compaction_only_after128',{'compact':lambda:compact_state(raw_state)},1,repeats=101,unit='compactions')
        measure('original_prefill128_boundary_cost',{
            'without_compaction':lambda:advance(base,prefix,compact=False),
            'with_compaction':lambda:advance(base,prefix,compact=True)},128)
    # This dispatch work deliberately does not alter multi-token training execution.
    train_ids=torch.randint(0,50257,(2,32));targets=torch.randint(0,50257,(2,32))
    subset=['original','reference_k2','singleton_bmm_k2','singleton_linear_k2']
    for k in subset:models[k].train()
    def train_step(m):
        m.zero_grad(set_to_none=True)
        F.cross_entropy(m(train_ids).flatten(0,1),targets.flatten()).backward()
    measure('full_forward_backward_batch2x32',{k:lambda m=models[k]:train_step(m) for k in subset},64,repeats=21)
    cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),platform.processor())
    report={'engineering_only':True,'optimizer_updates':0,'checkpoint':receipt,'torch':str(torch.__version__),
        'cpu':cpu,'threads':1,'dtype':'float32','device':'cpu','validation':validation,'benchmarks':benchmarks,
        'temporary_selected_weight_bytes_per_ffn':{'k2':2*2*169*64*4,'k5':2*5*169*64*4},
        'limits':['Singleton dispatch only; batched decode and prefill retain reference dispatcher.',
                  'Compaction frees old backing storage only when other references are dropped.',
                  'No GPU, compiled kernel, process peak memory or language improvement claim.']}
    (HERE/'benchmark_results.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,default=DEFAULT_CHECKPOINT)
    main(p.parse_args().checkpoint)
