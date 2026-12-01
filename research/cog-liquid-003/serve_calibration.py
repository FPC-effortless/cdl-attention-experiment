"""COG-LIQUID-003: held-out language token stream, random weights; systems calibration only."""
import argparse, hashlib, json, statistics, time, platform
from pathlib import Path
import numpy as np
import torch
from model import Model, SIZES, SCHEDULES, fit

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()

def tensors(s):
    if isinstance(s, torch.Tensor):yield s
    elif isinstance(s, (tuple,list)):
        for x in s:yield from tensors(x)

def stats(s):
    xs=list(tensors(s)); storages={x.untyped_storage().data_ptr():x.untyped_storage().nbytes() for x in xs}
    return {'logical_bytes':sum(x.numel()*x.element_size() for x in xs),'backing_bytes':sum(storages.values()),'tensor_count':len(xs),'unique_storages':len(storages)}

def compact(s):
    if isinstance(s,torch.Tensor):return s.clone(memory_format=torch.contiguous_format)
    if isinstance(s,list):return [compact(x) for x in s]
    if isinstance(s,tuple):return tuple(compact(x) for x in s)
    return s

def run(args):
    data=Path(args.data); manifest=json.loads((data/'manifest.json').read_text()); valid=np.memmap(data/'valid.bin',dtype='<u2',mode='r'); assert sha(data/'valid.bin')==manifest['streams']['valid']['token_sha256']; assert sha(data/'tokenizer.json')==manifest['tokenizer_sha256']; assert sha(data/'train.bin')==manifest['streams']['train']['token_sha256']
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    metadata=dict(torch=str(torch.__version__),platform=platform.platform(),threads=2,precision='fp32',batch=1,prefill_chunk=256,decode_tokens=8,repeats=3,seed=17,weights='random initialized',valid_sha256=sha(data/'valid.bin'),train_sha256=sha(data/'train.bin'),tokenizer_sha256=sha(data/'tokenizer.json'),manifest_sha256=sha(data/'manifest.json'),model_sha256=sha(Path(__file__).parent/'model.py'))
    cases={1700000:(list(SCHEDULES),[256,2048,8192]),17000000:(['liquid','lfm','gqa','free'],[256,2048,8192]),170000000:(['liquid','lfm','gqa','free'],[256,2048])}
    out=Path(args.out);out.write_text(json.dumps({'metadata':metadata})+'\n')
    x=torch.from_numpy(np.array(valid[:8208],dtype=np.int64))[None]
    with torch.inference_mode():
        size=args.size;arms,lengths=cases[size]
        if args.arms:arms=args.arms.split(',')
        for arm in arms:
            torch.manual_seed(17);config,n=fit(size,SIZES[size],arm);m=Model(config).eval();m(x[:,:16]);state=None;prev=0;elapsed=0.
            for length in lengths:
                start=time.perf_counter()
                for pos in range(prev,length,256):z,state=m(x[:,pos:min(pos+256,length)],state,carry=True)
                elapsed+=time.perf_counter()-start;prev=length
                assert torch.isfinite(z).all(); raw=stats(state); cs=compact(state); c=stats(cs)
                assert raw['logical_bytes']==c['logical_bytes']==c['backing_bytes']
                times=[]
                for _ in range(3):
                    s=cs; start=time.perf_counter()
                    for i in range(8):o,s=m(x[:,length+i:length+i+1],s,carry=True)
                    times.append((time.perf_counter()-start)/8);assert torch.isfinite(o).all()
                a,aa=m(x[:,length:length+1],state,carry=True); b,bb=m(x[:,length:length+1],cs,carry=True);err=(a-b).abs().max().item();assert err<1e-5,err
                row=dict(size=size,arm=arm,params=n,context=length,prefill_seconds=elapsed,prefill_tps=length/elapsed,median_decode_ms=1000*statistics.median(times),decode_ms=[1000*t for t in times],raw_state=raw,compact_state=c,compaction_logit_error=err)
                with out.open('a') as f:f.write(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True)
            del m,state,cs,s,a,b,aa,bb,o,z

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--size',type=int,choices=SIZES,required=True);p.add_argument('--arms');run(p.parse_args())
