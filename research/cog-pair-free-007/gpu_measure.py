"""Bounded CUDA operator experiment; no fitting, optimizer, or task claim.

Dense methods compute exactly the same recurrence. The indexed method is a
separate one-hot specialization with supplied integer routes, not a dense-model
replacement. All figures exclude upstream key/query/value/routing projections.
"""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import statistics
import time
import traceback
import torch
from torch.nn import functional as F
from pair_free_delta import serial_delta, affine_prefix_delta, indexed_decode_

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
REFERENCE=Path(os.environ.get('COG007_REFERENCE',str(ROOT/'recovered/evidence/cog040_native_sparse_impl/reference/cog040_lr_bridge/model.py')))
REFERENCE_SHA256='eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8'
INDEXED=Path(os.environ.get('COG007_INDEXED_REFERENCE',str(ROOT/'cog_agent_memory_004/indexed_memory.py')))
INDEXED_SHA256='ab3f94f31d1e929794c02cdb862d8dfc5f8a67b9031c9433da4b364b77f6b6cf'
METHODS=('native_chunk32','pair_free_serial','pair_free_affine32','indexed_fixed_route_scan')
BATCHES=(1,16)
LENGTHS=(128,512)
KEYS,VALUES=24,32
WARMUPS,REPEATS,DECODE_STEPS=3,5,128

class BudgetEnded(Exception):pass

def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load(path,digest,name):
    if sha(path)!=digest:raise ValueError(f'Unqualified source bytes: {path}')
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def expired(deadline):
    if time.monotonic()>=deadline:raise BudgetEnded('Declared benchmark budget ended')

def generate(batch,length,device,seed):
    gen=torch.Generator(device=device).manual_seed(seed)
    k=F.normalize(torch.randn(batch,length,KEYS,device=device,generator=gen),dim=-1)
    q=F.normalize(torch.randn(batch,length,KEYS,device=device,generator=gen),dim=-1)
    v=torch.randn(batch,length,VALUES,device=device,generator=gen)
    beta=torch.rand(batch,length,device=device,generator=gen)
    state=torch.randn(batch,KEYS,VALUES,device=device,generator=gen)
    write=torch.randint(KEYS,(batch,length),device=device,generator=gen)
    read=torch.randint(KEYS,(batch,length,1),device=device,generator=gen)
    return (k,v,q,beta,state),(write,read,beta,v,state)

def maxerr(a,b):return float((a-b).abs().max()) if a.numel() else 0.

def diff(reference,candidate):
    return dict(max_abs=maxerr(reference,candidate),
                relative_linf=maxerr(reference,candidate)/max(1.,float(reference.abs().max())))

def gradient_run(fn,base):
    xs=tuple(x.detach().clone().requires_grad_(True) for x in base)
    y,state=fn(*xs)
    # Fixed deterministic weights make each input's gradient comparison useful.
    wy=torch.linspace(-1.,1.,y.numel(),device=y.device).reshape_as(y)
    ws=torch.linspace(.5,-.5,state.numel(),device=state.device).reshape_as(state)
    grads=torch.autograd.grad((y*wy).sum()+(state*ws).sum(),xs)
    return y.detach(),state.detach(),tuple(x.detach() for x in grads)

def parity(native,indexed_scan,device,deadline):
    rows=[]
    for length in (1,33,128):
        expired(deadline)
        dense,routes=generate(2,length,device,71000+length)
        if length==33:
            dense[3][:,::2]=0;dense[3][:,1::2]=1
        expected=gradient_run(native,dense)
        for name,fn in [('pair_free_serial',serial_delta),('pair_free_affine32',affine_prefix_delta)]:
            actual=gradient_run(fn,dense)
            for a,b in zip(expected[:2],actual[:2]):
                torch.testing.assert_close(a,b,atol=5e-4,rtol=5e-4)
            for a,b in zip(expected[2],actual[2]):
                torch.testing.assert_close(a,b,atol=5e-4,rtol=5e-4)
            rows.append(dict(method=name,length=length,output=diff(expected[0],actual[0]),
                state=diff(expected[1],actual[1]),
                gradients={name:diff(a,b) for name,a,b in zip(('k','v','q','beta','initial'),expected[2],actual[2])}))
    # Verify the indexed special case and its three meaningful continuous gradients.
    dense,routes=generate(2,33,device,71133)
    write,read,beta,v,initial=routes
    k=F.one_hot(write,KEYS).to(v.dtype)
    q=F.one_hot(read.squeeze(-1),KEYS).to(v.dtype)
    def fixed_dense(b,v,s):return native(k,v,q,b,s)
    def fixed_indexed(b,v,s):
        y,final=indexed_scan(write,read,b,v,s)
        return y.squeeze(-2),final
    expected=gradient_run(fixed_dense,(beta,v,initial))
    actual=gradient_run(fixed_indexed,(beta,v,initial))
    for a,b in zip(expected[:2],actual[:2]):torch.testing.assert_close(a,b,atol=5e-4,rtol=5e-4)
    for a,b in zip(expected[2],actual[2]):torch.testing.assert_close(a,b,atol=5e-4,rtol=5e-4)
    rows.append(dict(method='indexed_onehot_specialization',length=33,
        output=diff(expected[0],actual[0]),state=diff(expected[1],actual[1]),
        gradients={name:diff(a,b) for name,a,b in zip(('beta','v','initial'),expected[2],actual[2])},
        supplied_integer_routes=True,route_gradients_tested=False))
    decoded=[]
    with torch.inference_mode():
        state=initial.clone()
        for t in range(33):
            y,state=indexed_decode_(write[:,t],read[:,t,0],beta[:,t],v[:,t],state)
            decoded.append(y)
        actual_y=torch.stack(decoded,1)
        torch.testing.assert_close(expected[0],actual_y,atol=5e-4,rtol=5e-4)
        torch.testing.assert_close(expected[1],state,atol=5e-4,rtol=5e-4)
        rows.append(dict(method='indexed_onehot_inplace_decode',length=33,
            output=diff(expected[0],actual_y),state=diff(expected[1],state),
            supplied_integer_routes=True,gradient_tested=False))
    return dict(passed=True,dtype='float32',atol=5e-4,rtol=5e-4,cases=rows)

def make_call(method,dense,routes,native,indexed_scan,training):
    if method=='indexed_fixed_route_scan':
        write,read,beta,v,initial=routes
        leaves=tuple(x.detach().clone().requires_grad_(training) for x in (beta,v,initial))
        def call():
            y,state=indexed_scan(write,read,*leaves)
            return y.squeeze(-2),state
        return call,leaves
    leaves=tuple(x.detach().clone().requires_grad_(training) for x in dense)
    fn={'native_chunk32':native,'pair_free_serial':serial_delta,'pair_free_affine32':affine_prefix_delta}[method]
    return lambda:fn(*leaves),leaves

def measure_cell(method,batch,length,mode,native,indexed_scan,device,deadline):
    dense,routes=generate(batch,length,device,72000+batch*1000+length)
    training=mode=='forward_backward'
    call,leaves=make_call(method,dense,routes,native,indexed_scan,training)
    rows=[]
    for trial in range(WARMUPS+REPEATS):
        expired(deadline)
        for leaf in leaves:leaf.grad=None
        torch.cuda.synchronize(device)
        baseline=torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start=time.perf_counter();begin.record()
        if training:
            y,state=call()
            loss=y.square().mean()+state.square().mean()
            loss.backward()
        else:
            with torch.inference_mode():y,state=call()
        end.record();torch.cuda.synchronize(device)
        wall=time.perf_counter()-start
        record=dict(wall_seconds=wall,cuda_elapsed_ms=begin.elapsed_time(end),
            allocated_baseline_bytes=baseline,
            peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(device),
            peak_increment_bytes=torch.cuda.max_memory_allocated(device)-baseline,
            returned_state_logical_bytes=state.numel()*state.element_size(),
            returned_state_backing_storage_bytes=state.untyped_storage().nbytes())
        if trial>=WARMUPS:rows.append(record)
        del y,state
        if training:del loss
    return dict(method=method,batch=batch,length=length,mode=mode,status='complete',
        supplied_integer_routes=method=='indexed_fixed_route_scan',
        mathematical_scope='onehot_specialization' if method=='indexed_fixed_route_scan' else 'same_dense_recurrence',
        gradient_inputs=['beta','v','initial'] if method=='indexed_fixed_route_scan' else ['k','v','q','beta','initial'],
        warmups=WARMUPS,repeats=REPEATS,samples=rows,
        median_wall_seconds=statistics.median(r['wall_seconds'] for r in rows),
        median_cuda_elapsed_ms=statistics.median(r['cuda_elapsed_ms'] for r in rows),
        max_peak_allocated_cuda_bytes=max(r['peak_allocated_cuda_bytes'] for r in rows),
        max_peak_increment_bytes=max(r['peak_increment_bytes'] for r in rows),
        persistent_logical_state_bytes=batch*KEYS*VALUES*4,
        max_returned_state_backing_storage_bytes=max(r['returned_state_backing_storage_bytes'] for r in rows),
        state_storage_scope='backing storage directly retained by returned state; excludes autograd graph and other controller state',
        retained_outputs_bytes=batch*length*VALUES*4)

def decode_cell(method,batch,native,device,deadline):
    dense,routes=generate(batch,DECODE_STEPS,device,73000+batch)
    k,v,q,beta,initial=dense
    write,read,_,_,_=routes
    fn={'native_chunk32':native,'pair_free_serial':serial_delta,'pair_free_affine32':affine_prefix_delta}.get(method)
    rows=[]
    for trial in range(WARMUPS+REPEATS):
        expired(deadline)
        with torch.inference_mode():
            state=initial.clone()
            torch.cuda.synchronize(device)
            baseline=torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start=time.perf_counter();begin.record()
            for t in range(DECODE_STEPS):
                if fn is None:
                    y,state=indexed_decode_(write[:,t],read[:,t,0],beta[:,t],v[:,t],state)
                else:
                    y,state=fn(k[:,t:t+1],v[:,t:t+1],q[:,t:t+1],beta[:,t:t+1],state)
            end.record();torch.cuda.synchronize(device)
            wall=time.perf_counter()-start
            record=dict(wall_seconds=wall,cuda_elapsed_ms=begin.elapsed_time(end),
                allocated_baseline_bytes=baseline,
                peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(device),
                peak_increment_bytes=torch.cuda.max_memory_allocated(device)-baseline,
                returned_state_logical_bytes=state.numel()*state.element_size(),
                returned_state_backing_storage_bytes=state.untyped_storage().nbytes())
            if trial>=WARMUPS:rows.append(record)
            del y,state
    median=statistics.median(r['wall_seconds'] for r in rows)
    return dict(method=method,batch=batch,length=1,mode='decode_128_carried_steps',status='complete',
        supplied_integer_routes=fn is None,
        mathematical_scope='onehot_specialization' if fn is None else 'same_dense_recurrence',
        decode_implementation='indexed_decode_' if fn is None else method,
        warmups=WARMUPS,repeats=REPEATS,steps_per_repeat=DECODE_STEPS,samples=rows,
        median_wall_seconds=median,median_cuda_elapsed_ms=statistics.median(r['cuda_elapsed_ms'] for r in rows),
        mean_batch_step_seconds_at_median=median/DECODE_STEPS,
        events_per_second_at_median=batch*DECODE_STEPS/median,
        max_peak_allocated_cuda_bytes=max(r['peak_allocated_cuda_bytes'] for r in rows),
        max_peak_increment_bytes=max(r['peak_increment_bytes'] for r in rows),
        persistent_logical_state_bytes=batch*KEYS*VALUES*4,
        max_returned_state_backing_storage_bytes=max(r['returned_state_backing_storage_bytes'] for r in rows),
        state_storage_scope='backing storage directly retained by returned state; excludes autograd graph and other controller state')

def main(args):
    device=torch.device(args.device)
    if device.type!='cuda' or not torch.cuda.is_available():
        raise RuntimeError('This scientific operator measurement requires CUDA; no CPU fallback')
    if args.max_seconds<=0:raise ValueError('Positive runtime budget required')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.cuda.set_device(device)
    native=load(REFERENCE,REFERENCE_SHA256,'cog007_native_gpu').delta
    indexed_scan=load(INDEXED,INDEXED_SHA256,'cog007_indexed_gpu').scan_indexed_memory
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();deadline=start+args.max_seconds
    manifest=dict(study='cog-pair-free-007-operator-gpu',dtype='float32',keys=KEYS,values=VALUES,
        batches=list(BATCHES),prefill_lengths=list(LENGTHS),methods=list(METHODS),
        modes=['inference_prefill','forward_backward','decode_128_carried_steps'],
        warmups=WARMUPS,repeats=REPEATS,decode_steps=DECODE_STEPS,
        max_seconds=args.max_seconds,expected_cells=len(METHODS)*len(BATCHES)*(2*len(LENGTHS)+1),
        source_hashes={'native_model.py':REFERENCE_SHA256,'indexed_memory.py':INDEXED_SHA256,
                       'pair_free_delta.py':sha(HERE/'pair_free_delta.py'),'gpu_measure.py':sha(__file__)},
        runtime=dict(torch=torch.__version__,python=platform.python_version(),cuda=torch.version.cuda,
                     device_name=torch.cuda.get_device_name(device),device=str(device),cpu_threads=2),
        training_optimizer_steps=0,model_fits=0,upstream_projection_cost_included=False,
        all_fixture_inputs_resident_at_baseline=True,
        allocation_scope='allocated bytes; increment subtracts live fixture inputs; excludes caching-allocator reserved memory',
        scope='isolated memory operators; indexed methods have supplied onehot routes; no model or agent capability claim')
    atomic(output/'MANIFEST.json',manifest)
    result=dict(manifest=manifest,cells=[],complete=False,phase='parity',elapsed_seconds=0.)
    def persist():
        result['elapsed_seconds']=time.monotonic()-start;atomic(output/'RESULTS.json',result)
    persist()
    try:
        proof=parity(native,indexed_scan,device,deadline)
        result['parity']=proof;atomic(output/'PARITY.json',proof)
        print(json.dumps(dict(phase='parity',passed=True,cases=len(proof['cases']))),flush=True)
        result['phase']='measurement';persist()
        grid=[(method,batch,length,mode) for batch in BATCHES for length in LENGTHS
              for mode in ('inference_prefill','forward_backward') for method in METHODS]
        grid += [(method,batch,1,'decode_128_carried_steps') for batch in BATCHES for method in METHODS]
        for index,(method,batch,length,mode) in enumerate(grid):
            expired(deadline)
            gc.collect();torch.cuda.empty_cache()
            try:
                if mode=='decode_128_carried_steps':
                    cell=decode_cell(method,batch,native,device,deadline)
                else:
                    cell=measure_cell(method,batch,length,mode,native,indexed_scan,device,deadline)
            except torch.cuda.OutOfMemoryError as error:
                cell=dict(method=method,batch=batch,length=length,mode=mode,status='cuda_oom',error=str(error))
                gc.collect();torch.cuda.empty_cache()
            atomic(output/f'cell_{index:02d}_{method}_b{batch}_t{length}_{mode}.json',cell)
            result['cells'].append(cell);persist()
            print(json.dumps({k:v for k,v in cell.items() if k not in ('samples','error')}),flush=True)
        result['complete']=len(result['cells'])==manifest['expected_cells'] and all(c['status']=='complete' for c in result['cells'])
        result['phase']='complete' if result['complete'] else 'completed_with_failed_cells'
    except BudgetEnded:
        result['phase']='budget_stop';result['complete']=False
        print(json.dumps(dict(phase='budget_stop',cells_completed=len(result['cells']))),flush=True)
    except BaseException as error:
        result['phase']='error';result['error_type']=type(error).__name__;result['error']=str(error)
        traceback.print_exc();raise
    finally:
        persist()
        print(json.dumps(dict(phase=result['phase'],complete=result['complete'],
            cells=len(result['cells']),expected_cells=manifest['expected_cells'],elapsed_seconds=result['elapsed_seconds'])),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--max-seconds',type=float,default=600.)
    main(parser.parse_args())
