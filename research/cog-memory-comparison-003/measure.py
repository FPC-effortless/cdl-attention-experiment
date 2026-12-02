"""Initialization quality identity and CPU cost, separate from continuation fits."""
import copy,json,platform,random,statistics,time
import numpy as np
import torch
from torch.nn import functional as F
from model import HERE,load_reference,build_variants,hidden,state_bytes
from train import development_loss

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True);torch.manual_seed(44041)
    base,receipt=load_reference();base.eval();models=build_variants(base)
    models['pairs_factorized']=copy.deepcopy(models['pairs'])
    models['cycle_factorized']=copy.deepcopy(models['pairs_cycle'])
    for name in ['pairs_factorized','cycle_factorized']:
        for layer in models[name].core.blocks:layer.comparison.projection='factorized'
    panel=np.load(HERE/'training_recovery/packed/dev.npy',allow_pickle=False)
    initial={}
    for name in ['original','pairs_factorized']:
        initial[name]=development_loss(models[name],panel,torch.device('cpu'),4,128)
    assert abs(initial['original']-initial['pairs_factorized'])<2e-5
    print('initial_development',initial,flush=True)
    memory={};x=torch.randint(0,50257,(1,128))
    for name,m in models.items():
        m.train();m.zero_grad(set_to_none=True)
        excluded={t.untyped_storage().data_ptr() for t in list(m.parameters())+list(m.buffers())+[x]}
        stores={}
        def pack(t):
            st=t.untyped_storage();key=st.data_ptr()
            if key not in excluded:stores[key]=st
            return t
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
            features,state=hidden(m,x)
        memory[name]={'saved_tensor_storage_bytes_excluding_parameters_buffers_input':sum(s.nbytes() for s in stores.values()),
            'state':state_bytes(state),'parameters':sum(p.numel() for p in m.parameters())}
        features.square().mean().backward();m.zero_grad(set_to_none=True)
        del features,state,stores;m.eval()
    benchmarks={};rng=random.Random(44041)
    def measure(name,funcs,tokens,repeats=31):
        for _ in range(5):
            for f in funcs.values():f()
        times={k:[] for k in funcs}
        for _ in range(repeats):
            keys=list(funcs);rng.shuffle(keys)
            for k in keys:
                t=time.perf_counter_ns();out=funcs[k]();elapsed=time.perf_counter_ns()-t
                times[k].append(elapsed/1e6);del out
        benchmarks[name]={'tokens':tokens,'repeats':repeats,'modes':{k:{'median_ms':statistics.median(v),'raw_ms':v} for k,v in times.items()}}
        print(name,{k:round(v['median_ms'],4) for k,v in benchmarks[name]['modes'].items()},flush=True)
    def serve(m,tokens,state=None):
        h,s=hidden(m,tokens,state)
        return F.linear(h[:,-1],m.core.emb.weight),s
    with torch.inference_mode():
        for n in [128,512]:
            xx=torch.randint(0,50257,(1,n))
            measure(f'prefill{n}',{k:lambda m=m:serve(m,xx) for k,m in models.items()},n)
        prefix=torch.randint(0,50257,(1,128));token=torch.tensor([[50256]])
        states={k:serve(m,prefix)[1] for k,m in models.items()}
        measure('decode_one_token',{k:lambda m=m,s=states[k]:serve(m,token,s) for k,m in models.items()},1,repeats=61)
    trainx=torch.randint(0,50257,(2,32));labels=torch.randint(0,50257,(2,32))
    for m in models.values():m.train()
    def backward(m):
        m.zero_grad(set_to_none=True)
        F.cross_entropy(m(trainx).flatten(0,1),labels.flatten()).backward()
    measure('forward_backward_batch2x32',{k:lambda m=m:backward(m) for k,m in models.items()},64,repeats=21)
    cpu=next((s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),platform.processor())
    r={'checkpoint':receipt,'engineering_only':True,'scientific_optimizer_updates':0,'torch':str(torch.__version__),
        'device':'cpu','dtype':'float32','threads':1,'cpu':cpu,'initial_development':initial,
        'backbone_saved_tensor_memory':memory,'benchmarks':benchmarks,
        'limits':['Zero output heads mean initialization quality equivalence, not a learned gain.',
                  'Memory is end-forward saved-tensor backing storage, not process peak or full-vocabulary training peak.',
                  'No GPU speed, trained quality or zero runtime-cost claim.']}
    (HERE/'measurements.json').write_text(json.dumps(r,indent=2)+'\n')

if __name__=='__main__':main()
