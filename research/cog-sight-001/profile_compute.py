"""No-fit engineering profiler: real train images, backward only, no optimizer step."""
import argparse,hashlib,json,time,platform
from pathlib import Path
import torch
import numpy as np
from torch.profiler import profile,ProfilerActivity
from dense_detection import DenseSight,loss
from train import Data,collate,sync

def digest(m):
    h=hashlib.sha256()
    for k,v in m.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def analytic(mode,batch):
    n,d,s,q=144,64,32,720
    common=33841152+1769472+5898240+1152000
    block={'relational':4819968,'local':4239360,'attention':6884352}[mode]
    return batch*(common+4*block)+110592
def main():
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,default=Path('data'));a=p.parse_args()
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA required; no fallback')
    torch.set_num_threads(2);dev=torch.device(a.device);a.root.mkdir(parents=True,exist_ok=True)
    ds=Data(a.root,'train',192);assert len(ds)==2501
    indices=np.random.default_rng(1011).choice(len(ds),size=16,replace=False).tolist()
    x,t,ids=collate([ds[i] for i in indices]);x=x.to(dev)
    result={'scope':'engineering profile only, no optimizer or weight updates','torch':torch.__version__,'device':a.device,'hardware':torch.cuda.get_device_name(dev) if dev.type=='cuda' else platform.processor() or platform.machine(),'batch_ids':ids,'dataset':'VOC07 train','precision':'float32','profiles':[]}
    for mode in ['relational','local','attention']:
        torch.manual_seed(1011);m=DenseSight(mode).to(dev);m.train();before=digest(m)
        for bs in [1,16]:
            def step():
                m.zero_grad(set_to_none=True);l,b=m(x[:bs]);z=loss(l,b,t[:bs]);z.backward();return z
            step();sync(dev);times=[]
            if dev.type=='cuda':torch.cuda.reset_peak_memory_stats(dev)
            for _ in range(5):
                sync(dev);start=time.perf_counter();step();sync(dev);times.append(time.perf_counter()-start)
            peak=torch.cuda.max_memory_allocated(dev) if dev.type=='cuda' else None
            acts=[ProfilerActivity.CPU]+([ProfilerActivity.CUDA] if dev.type=='cuda' else [])
            with profile(activities=acts,record_shapes=True,with_flops=True) as prof:step();sync(dev)
            ops=[{'op':e.key,'count':e.count,'profiler_flops':int(e.flops or 0),'self_cpu_us':float(e.self_cpu_time_total)} for e in prof.key_averages()]
            result['profiles'].append({'mode':mode,'batch':bs,'total_parameters':sum(p.numel() for p in m.parameters()),'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'parameters_with_gradient':sum(p.numel() for p in m.parameters() if p.grad is not None),'analytic_forward_mac_batch':analytic(mode,bs),'profiler_supported_flops_sum':sum(e['profiler_flops'] for e in ops),'unsupported_or_zero_flop_ops':[e['op'] for e in ops if not e['profiler_flops']],'ops':ops,'forward_backward_seconds':times,'median_seconds':float(np.median(times)),'peak_cuda_allocated_bytes':peak})
        assert digest(m)==before,'weights changed'
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2))
    print(json.dumps({'scope':result['scope'],'profiles':[{k:v for k,v in r.items() if k not in ('ops','unsupported_or_zero_flop_ops')} for r in result['profiles']]}),flush=True)
if __name__=='__main__':main()
