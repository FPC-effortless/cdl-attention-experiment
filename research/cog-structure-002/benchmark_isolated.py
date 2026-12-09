"""Isolated compiled arm runner derived from pinned STRUCTURE-002 benchmark.py.
Launch via run_compiled_recovery.py; each process has exactly one arm and shape.
No change to runtime.py or historical benchmark.py.
"""
import argparse
import gc
import hashlib
import json
import math
import platform
import random
import statistics
import time
from pathlib import Path
import torch
import runtime as rt

p=argparse.ArgumentParser()
p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
p.add_argument('--lengths',type=int,nargs='+',default=[128,1024])
p.add_argument('--batches',type=int,nargs='+',default=[1])
p.add_argument('--repeats',type=int,default=11)
p.add_argument('--compile',action='store_true')
p.add_argument('--profile',action='store_true')
p.add_argument('--output',required=True)
p.add_argument('--arm',choices=['native','rotation','anisotropic'],required=True)
a=p.parse_args()
if not a.compile or a.device!='cuda' or len(a.lengths)!=1 or len(a.batches)!=1 or a.repeats<11:
    p.error('One compiled CUDA arm/shape per process; at least 11 repeats')
if Path(a.output).exists():
    p.error('Refusing to overwrite evidence')
if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
torch.set_num_threads(2)
torch.set_float32_matmul_precision('highest')
if a.compile:
    rt.scalar_scan=torch.compile(rt.scalar_scan,fullgraph=True)
    rt.paired_scan=torch.compile(rt.paired_scan,fullgraph=True)

def sync():
    if a.device=='cuda':torch.cuda.synchronize()
def measure(fn):
    sync();start=time.perf_counter();fn();sync();first=time.perf_counter()-start
    for _ in range(2):fn()
    sync();times=[]
    for _ in range(a.repeats):
        sync();start=time.perf_counter();fn();sync();times.append((time.perf_counter()-start)*1000)
    return {'first_call_s':first,'raw_ms':times,'p50_ms':statistics.median(times),'p95_ms':sorted(times)[math.ceil(.95*len(times))-1]}

def save():
    Path(a.output).write_text(json.dumps(report,indent=2))

report={'scope':'untrained systems screen; synthetic input IDs, not semantic evaluation','torch':torch.__version__,
        'device':a.device,'hardware':torch.cuda.get_device_name(0) if a.device=='cuda' else platform.processor(),
        'config':vars(a),'source_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')},'rows':[]}
rng=random.Random(173)
for batch in a.batches:
    for length in a.lengths:
        arms=[(a.arm,True)]
        rng.shuffle(arms)
        for order,(mode,optimized) in enumerate(arms):
            row={'mode':mode,'optimized':optimized,'batch':batch,'length':length,'order':order}
            model=None;opt=None;state=None
            try:
                gc.collect()
                if a.device=='cuda':torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                model=rt.build(mode,optimized).to(a.device).eval()
                if mode!='native':
                    for b in model.blocks:b.angle_gain.data.fill_(.2)
                gen=torch.Generator().manual_seed(173)
                x=torch.randint(0,256,(batch,length),generator=gen).to(a.device)
                row['parameters']=sum(p.numel() for p in model.parameters())
                with torch.no_grad():
                    row['prefill']=measure(lambda:model(x,carry=True))
                    _,state=model(x,carry=True)
                    row['decode']=measure(lambda:model(x[:,:1],state=state,carry=True))
                # Same SGD work for all arms; systems measurement only.
                model.train();opt=torch.optim.SGD(model.parameters(),lr=1e-4)
                def step():
                    opt.zero_grad(set_to_none=True)
                    loss=torch.nn.functional.cross_entropy(model(x).reshape(-1,256),x.roll(-1,1).reshape(-1))
                    loss.backward();opt.step()
                row['training_step']=measure(step)
                if a.profile and batch==a.batches[0] and length==a.lengths[0]:
                    activities=[torch.profiler.ProfilerActivity.CPU]
                    if a.device=='cuda':activities.append(torch.profiler.ProfilerActivity.CUDA)
                    with torch.profiler.profile(activities=activities) as prof:step();sync()
                    events=prof.key_averages()
                    events=sorted(events,key=lambda e:getattr(e,'self_device_time_total',0)+e.self_cpu_time_total,reverse=True)[:25]
                    row['profile']=[{'op':e.key,'count':e.count,'self_cpu_us':e.self_cpu_time_total,'self_device_us':getattr(e,'self_device_time_total',0)} for e in events]
                row['peak_cuda_bytes']=torch.cuda.max_memory_allocated() if a.device=='cuda' else None
                row['status']='complete'
            except torch.cuda.OutOfMemoryError as e:row.update(status='oom',error=str(e))
            except Exception as e:row.update(status='failed',error=repr(e))
            finally:
                report['rows'].append(row);save()
                print(json.dumps({k:v for k,v in row.items() if k not in ('profile',)}),flush=True)
                model=None;opt=None;state=None;gc.collect()
                if a.device=='cuda':torch.cuda.empty_cache()
if len(report['rows'])!=1 or report['rows'][0]['status']!='complete':
    raise SystemExit(1)
print('COMPLETE',flush=True)
