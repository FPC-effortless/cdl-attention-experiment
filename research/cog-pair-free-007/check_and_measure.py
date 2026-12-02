"""Executed arithmetic/gradient tests and bounded CPU engineering timings."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time
import torch
from torch.nn import functional as F
from pair_free_delta import serial_delta, affine_prefix_delta, indexed_decode_

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REFERENCE=Path(os.environ.get('COG007_REFERENCE',str(ROOT/'recovered/evidence/cog040_native_sparse_impl/reference/cog040_lr_bridge/model.py')))
REFERENCE_SHA256='eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8'

def load_reference():
    assert hashlib.sha256(REFERENCE.read_bytes()).hexdigest()==REFERENCE_SHA256
    spec=importlib.util.spec_from_file_location('cog007_original',REFERENCE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.delta

def inputs(batch,length,keys,values,seed,dtype=torch.float64,variant='normalized'):
    gen=torch.Generator().manual_seed(seed)
    k=F.normalize(torch.randn(batch,length,keys,generator=gen,dtype=dtype),dim=-1)
    q=F.normalize(torch.randn(batch,length,keys,generator=gen,dtype=dtype),dim=-1)
    v=torch.randn(batch,length,values,generator=gen,dtype=dtype)
    beta=torch.rand(batch,length,generator=gen,dtype=dtype)
    state=torch.randn(batch,keys,values,generator=gen,dtype=dtype)
    if variant=='zero_key':k.zero_()
    if variant=='scaled_key':k=k*.3
    if variant=='gate_endpoints':
        beta[:,::2]=0;beta[:,1::2]=1
    return k,v,q,beta,state

def evaluate(fn,base,seed):
    xs=tuple(x.detach().clone().requires_grad_(True) for x in base)
    y,s=fn(*xs)
    gen=torch.Generator().manual_seed(seed)
    wy=torch.randn(y.shape,generator=gen,dtype=y.dtype)
    ws=torch.randn(s.shape,generator=gen,dtype=s.dtype)
    grads=torch.autograd.grad((y*wy).sum()+(s*ws).sum(),xs)
    return y.detach(),s.detach(),tuple(g.detach() for g in grads)

def error(a,b):return float((a-b).abs().max()) if a.numel() else 0.

def parity(original):
    cases=[]
    configs=[(1,3,5,'normalized'),(31,24,32,'normalized'),(32,24,32,'gate_endpoints'),
             (33,24,32,'normalized'),(128,24,32,'normalized'),(17,5,7,'zero_key'),
             (67,6,9,'scaled_key')]
    for index,(length,keys,values,variant) in enumerate(configs):
        base=inputs(2,length,keys,values,70700+index,variant=variant)
        reference=evaluate(original,base,600+index)
        for name,fn in [('serial',serial_delta),('affine32',affine_prefix_delta),
                        ('affine17',lambda *x:affine_prefix_delta(*x,chunk=17))]:
            candidate=evaluate(fn,base,600+index)
            forward=error(reference[0],candidate[0]);state=error(reference[1],candidate[1])
            gradients={n:error(a,b) for n,a,b in zip(('k','v','q','beta','initial'),reference[2],candidate[2])}
            assert max(forward,state,max(gradients.values()))<2e-10,(name,length,variant,gradients)
            cases.append(dict(implementation=name,length=length,keys=keys,values=values,
                variant=variant,forward_max_abs=forward,state_max_abs=state,gradient_max_abs=gradients))
    # Separate empty-time API test (legacy delta does not accept empty time).
    empty=inputs(2,0,24,32,70720)
    for fn in (serial_delta,affine_prefix_delta):
        y,s=fn(*empty);assert y.shape==(2,0,32) and s is empty[-1]
    return cases

def indexed_equivalence():
    sys.path.insert(0,str(ROOT/'cog_agent_memory_004'))
    from indexed_memory import scan_indexed_memory
    batch,length,keys,values=2,97,24,32
    gen=torch.Generator().manual_seed(70780)
    write=torch.randint(keys,(batch,length),generator=gen)
    read=torch.randint(keys,(batch,length),generator=gen)
    k=F.one_hot(write,keys).to(torch.float64);q=F.one_hot(read,keys).to(torch.float64)
    _,v,_,beta,initial=inputs(batch,length,keys,values,70781,variant='gate_endpoints')
    expected,expected_state=serial_delta(k,v,q,beta,initial)
    actual,actual_state=scan_indexed_memory(write,read[...,None],beta,v,initial)
    assert error(expected,actual.squeeze(-2))<1e-12
    assert error(expected_state,actual_state)<1e-12
    decoded=[];state=initial.clone();unchanged_checks=0
    with torch.inference_mode():
        for t in range(length):
            before=state.clone()
            output,state=indexed_decode_(write[:,t],read[:,t],beta[:,t],v[:,t],state)
            decoded.append(output)
            for b in range(batch):
                mask=torch.arange(keys)!=write[b,t]
                assert torch.equal(before[b,mask],state[b,mask]);unchanged_checks+=1
    decoded=torch.stack(decoded,1)
    assert error(expected,decoded)<1e-12 and error(expected_state,state)<1e-12
    return dict(passed=True,length=length,off_address_bitwise_checks=unchanged_checks,
        scan_forward_max_abs=error(expected,actual.squeeze(-2)),
        scan_state_max_abs=error(expected_state,actual_state),
        decode_forward_max_abs=error(expected,decoded),
        interpretation='one-hot structural specialization; not a trained routing result')

def state_magnitude_counterexample():
    # Legal bounded inputs can add along a direction orthogonal to current M.
    # V=1, K=2, beta=1/2 and |v|=1 then give ||M_T||^2=T/4.
    length=1024
    state=torch.zeros(2,dtype=torch.float64)
    keys=[]
    for t in range(length):
        key=(torch.tensor([1.,0.],dtype=torch.float64) if t==0
             else torch.stack((-state[1],state[0]))/state.norm())
        keys.append(key)
        state=state+.5*key
    k=torch.stack(keys)[None]
    v=torch.ones(1,length,1,dtype=torch.float64)
    beta=torch.full((1,length),.5,dtype=torch.float64)
    _,final=serial_delta(k,v,k,beta,torch.zeros(1,2,1,dtype=torch.float64))
    norm=float(final.norm());expected=.5*length**.5
    assert abs(norm-expected)<1e-10
    return dict(length=length,beta=.5,value_magnitude=1.,key_norm=1.,
        final_state_norm=norm,expected_final_state_norm=expected,
        conclusion='bounded input values and normalized keys do not imply a time-independent bound on dense-key memory magnitude')

def saved_tensors(fn,base):
    logical=0;storages={};count=0
    def pack(t):
        nonlocal logical,count
        logical+=t.numel()*t.element_size();count+=1
        storage=t.untyped_storage();storages[storage.data_ptr()]=storage.nbytes()
        return t
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
        xs=tuple(x.detach().clone().requires_grad_(True) for x in base)
        y,state=fn(*xs)
    # The graph is still alive here. This is retained tensor storage, not peak RSS.
    return dict(saved_tensor_count=count,saved_tensor_logical_bytes=logical,
                unique_saved_backing_storage_bytes=sum(storages.values()),
                scope='forward graph saved tensors only; excludes outputs/other allocations and is not peak RAM')

def benchmark(original):
    base=inputs(2,128,24,32,70800,dtype=torch.float32)
    methods={'native_chunk32':original,'pair_free_serial':serial_delta,'pair_free_affine32':affine_prefix_delta}
    rows=[]
    for name,fn in methods.items():
        with torch.inference_mode():
            for _ in range(3):fn(*base)
            times=[]
            for _ in range(15):
                start=time.perf_counter();fn(*base);times.append(time.perf_counter()-start)
        rows.append(dict(implementation=name,median_forward_seconds=statistics.median(times),
                         all_forward_seconds=times,saved_tensors=saved_tensors(fn,base)))
    return dict(batch=2,length=128,keys=24,values=32,dtype='float32',
        warmups=3,repeats=15,cpu_threads=torch.get_num_threads(),rows=rows,
        persistent_state_bytes=2*24*32*4,outputs_bytes=2*128*32*4,
        scientific_training_updates=0,scope='CPU engineering microbenchmark; not GPU or production serving evidence')

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    original=load_reference()
    proof=parity(original);sparse=indexed_equivalence();growth=state_magnitude_counterexample();timing=benchmark(original)
    cpu='unknown'
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                cpu=line.split(':',1)[1].strip();break
    except OSError:pass
    result=dict(passed=True,reference_sha256=REFERENCE_SHA256,observed_unix=time.time(),
        runtime=dict(python=platform.python_version(),torch=torch.__version__,cpu=cpu),
        parity_cases=proof,indexed_equivalence=sparse,state_magnitude_counterexample=growth,benchmark=timing,
        source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (HERE/'pair_free_delta.py',HERE/'check_and_measure.py')},
        scientific_fits=0,claims='exact recurrence implementation and arithmetic checks only')
    (HERE/'RESULTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,parity_cases=len(proof),
        max_forward_error=max(c['forward_max_abs'] for c in proof),
        max_gradient_error=max(max(c['gradient_max_abs'].values()) for c in proof),
        indexed_equivalence=sparse,benchmark=timing,runtime=result['runtime']),indent=2))

if __name__=='__main__':main()
