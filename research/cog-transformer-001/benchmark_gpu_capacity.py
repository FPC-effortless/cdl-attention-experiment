"""CUDA capacity sweep, common precision and allocator cap, optimized GQA baseline.
Random initialized weights unless a matching trained checkpoint is supplied; speed not quality.
"""
import argparse,gc,hashlib,json,random,statistics,time
from pathlib import Path
import torch
from model import build,state_bytes
from train import load
from decode_candidates import native_install,preallocated_install,restore

def run(model,seq,length,decode,chunk,mode,precision,repeats,device):
    samples=[];base_state=None
    for rep in range(repeats+1):
        old=[];s=None
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        try:
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16,enabled=precision=="bf16"):
                if mode=="gqa":
                    _,s=model(seq[:,:1],carry=True)
                    layers,last,old=preallocated_install(model,s,length+decode-1)
                    s=(layers,last);offset=1
                else:
                    old=native_install(model);offset=0
                while offset<length:
                    end=min(length,offset+chunk)
                    _,s=model(seq[:,offset:end],s,True);offset=end
                torch.cuda.synchronize();prefill=time.perf_counter()-started
                carried=state_bytes(s);start=time.perf_counter()
                for j in range(length,length+decode):
                    _,s=model(seq[:,j:j+1],s,True)
                torch.cuda.synchronize();elapsed=time.perf_counter()-start
                peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
                free,total=torch.cuda.mem_get_info()
                if rep:samples.append({"prefill_s":prefill,"decode_s":elapsed,"peak_allocated":peak,"peak_reserved":reserved,"device_used_at_end":total-free,"prefill_state_bytes":carried})
        finally:
            restore(old);del s
    return samples

def main():
    p=argparse.ArgumentParser();p.add_argument("--valid",required=True);p.add_argument("--out",required=True)
    p.add_argument("--cap-gib",type=float,required=True);p.add_argument("--precision",choices=["fp32","bf16"],default="bf16")
    p.add_argument("--modes",nargs="+",default=["gqa","hybrid_local","hybrid_assisted","native"],choices=["gqa","hybrid_local","hybrid_assisted","native"])
    p.add_argument("--contexts",nargs="+",type=int,default=[8192,32768]);p.add_argument("--batches",nargs="+",type=int,default=[1,2,4,8,16,32,64,128]);p.add_argument("--decode",type=int,default=32);p.add_argument("--chunk",type=int,default=512);p.add_argument("--repeats",type=int,default=3)
    a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError("CUDA required")
    if a.precision=="bf16" and not torch.cuda.is_bf16_supported():raise RuntimeError("BF16 unsupported; choose common precision")
    if min(a.cap_gib,*a.contexts,*a.batches,a.decode,a.chunk,a.repeats)<=0:raise ValueError("positive settings required")
    device=torch.device("cuda:0");torch.cuda.set_device(device);torch.backends.cuda.matmul.allow_tf32=False
    free,total=torch.cuda.mem_get_info();cap=int(a.cap_gib*1024**3)
    if cap>free:raise ValueError("requested allocator cap exceeds initial available memory")
    torch.cuda.set_per_process_memory_fraction(cap/total,device)
    docs=load(a.valid,min(a.contexts))[0]
    receipt={"scope":"same-device CUDA teacher-forced byte decode, random initial weights, preallocated full-GQA, reference COG kernels; allocator cap excludes context/driver memory","gpu":torch.cuda.get_device_name(device),"torch":str(torch.__version__),"cuda":torch.version.cuda,"cap_bytes":cap,"initial_free_bytes":free,"total_bytes":total,"precision":a.precision,"chunk":a.chunk,"decode":a.decode,"rows":[]}
    path=Path(a.out)
    for mode in a.modes:
        model=build(mode,seed=17).to(device).eval()
        for length in a.contexts:
            eligible=[d for d in docs if len(d)>=length+a.decode]
            if not eligible:raise ValueError("no eligible real text for context")
            for b in sorted(set(a.batches)):
                rng=random.Random(601+length)
                raw=[]
                for _ in range(b):
                    d=rng.choice(eligible);offset=rng.randrange(len(d)-length-a.decode+1)
                    raw.append(d[offset:offset+length+a.decode])
                seq=torch.tensor([list(x) for x in raw],dtype=torch.long,device=device)
                row={"mode":mode,"context":length,"batch":b,"input_sha256":hashlib.sha256(b"".join(raw)).hexdigest()}
                try:
                    samples=run(model,seq,length,a.decode,a.chunk,mode,a.precision,a.repeats,device)
                    d=statistics.median(x["decode_s"] for x in samples);pref=statistics.median(x["prefill_s"] for x in samples)
                    row|={"status":"measured","aggregate_decode_bytes_s":b*a.decode/d,"per_stream_decode_bytes_s":a.decode/d,"decode_ms_per_step":1000*d/a.decode,"aggregate_prefill_bytes_s":b*length/pref,"peak_allocated_bytes":max(x["peak_allocated"] for x in samples),"peak_reserved_bytes":max(x["peak_reserved"] for x in samples),"state_bytes":samples[0]["prefill_state_bytes"],"raw_repeats":samples}
                except torch.cuda.OutOfMemoryError:
                    row|={"status":"oom_under_allocator_cap"}
                finally:
                    del seq;gc.collect();torch.cuda.empty_cache()
                receipt["rows"].append(row);print(json.dumps(row),flush=True);path.write_text(json.dumps(receipt,indent=2))
                if row["status"]!="measured":break
        del model;gc.collect();torch.cuda.empty_cache()
if __name__=="__main__":main()
