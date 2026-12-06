"""Compare identical trained COG weights on real text; disposable steps only."""
import argparse,copy,contextlib,hashlib,json,statistics,time
from pathlib import Path
import torch
import torch.nn.functional as F
import tri_parent as tri
from cog_chunk_ops import grouped_scan,affine_delta
MODEL='758d943e6d680c5e40eba424c1308a6869c216c840d20a47c6e096d8e346e839'
DATA='3347bf23ce03e788044f237434fc41af369734532c64a8cc9186a2d62681c273'
NATIVE=(tri.scan,tri.delta)
DEVICES=('cpu','cuda')
ARMS={'reference':NATIVE,'scan':(grouped_scan,NATIVE[1]),'delta':(NATIVE[0],affine_delta),'combined':(grouped_scan,affine_delta)}
ATOLS=(2e-4,3e-5,5e-4,3e-5)
@contextlib.contextmanager
def implementation(ops):
    tri.scan,tri.delta=ops
    try:yield
    finally:tri.scan,tri.delta=NATIVE
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def flatten(o):
    if torch.is_tensor(o):yield o
    elif o is not None:
        for x in o:yield from flatten(x)
def diff(x,y,atol,rtol=2e-3):
    assert x.shape==y.shape
    d=(x-y).abs()
    return (float(d.max()),bool(torch.isfinite(d).all() and (d<=atol+rtol*y.abs()).all()))
def reduce_pairs(X,Y,atol,rtol=2e-3):
    vals=[diff(x,y,atol,rtol) for x,y in zip(X,Y,strict=True)]
    return dict(max_abs=max(v[0] for v in vals),passing=all(v[1] for v in vals))
def main():
    p=argparse.ArgumentParser()
    for k in ('wiki','parent','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',choices=DEVICES,required=True);p.add_argument('--timings',type=int,default=0)
    a=p.parse_args(); device=a.device; gpu=device=='cuda'
    torch.set_num_threads(2)
    # Highest precision for parity; separate high precision throughput can be measured after the gate.
    torch.set_float32_matmul_precision('highest')
    assert not gpu or torch.cuda.is_available()
    assert sha(a.parent)==MODEL and sha(a.wiki)==DATA
    state=torch.load(a.parent,weights_only=True,map_location='cpu')
    assert state['arm']=='cog' and state['step']==2400
    assert {int(s['step']) for s in state['optimizer']['state'].values()}=={4200}
    docs=[]
    with a.wiki.open() as f:
        for line in f:
            row=json.loads(line);raw=row['text'].encode()
            if len(raw)>769:docs.append(raw)
            if len(docs)==8:break
    assert len(docs)==8
    r={'device':torch.cuda.get_device_name() if gpu else 'CPU','torch':str(torch.__version__),'precision':'highest FP32','parent':MODEL,'corpus':DATA,'batch':8 if gpu else 1,'table':{}}
    def store():
        a.out.write_text(json.dumps(r,indent=2)+'\n')
    def sync():
        if gpu:torch.cuda.synchronize()
    for t in (512,545,768):
        batch=torch.tensor([list(x[:t+1]) for x in docs[:r['batch']]],dtype=torch.long,device=device)
        r['table'][t]={}
        def measure(arm,inputs,ops):
            m=tri.build('17m','H'*12,9301);m.load_state_dict(state['model']);m=m.to(device)
            opt=torch.optim.AdamW(m.parameters()); opt.load_state_dict(copy.deepcopy(state['optimizer']))
            for group in opt.param_groups:group['fused']=gpu;group['foreach']=False
            m.train()
            def step():
                opt.zero_grad(set_to_none=True)
                o,carry=m(inputs[:,:-1],carry=True)
                loss=F.cross_entropy(o.flatten(0,1),inputs[:,1:].reshape(-1))
                loss.backward()
                return o,carry,loss
            with implementation(ops):
                logits,carry,loss=step()
                gr=[p.grad.detach().cpu().clone() for p in m.parameters() if p.grad is not None]
                names=[k for k,v in m.named_parameters() if v.grad is not None]
                torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
                upd=[p.detach().cpu().clone() for p in m.parameters()]
                states=[x.detach().cpu().clone() for x in flatten(carry)]
                main_output=logits.detach().cpu(); loss_val=float(loss.detach())
                del logits,carry,loss
                m.eval()
                with torch.no_grad():
                    prefix,c0=m(inputs[:,:t//2],carry=True)
                    tail,c1=m(inputs[:,t//2:t],state=c0,carry=True)
                    resumed=tail.detach().cpu()
                    carried=[x.detach().cpu().clone() for x in flatten(c1)]
                return main_output,loss_val,states,names,gr,upd,resumed,carried
        ref=measure('reference',batch,NATIVE)
        for arm,ops in ARMS.items():
            if arm=='reference':continue
            s=measure(arm,batch,ops)
            assert ref[3]==s[3]
            out=dict(logits=reduce_pairs([s[0]],[ref[0]],ATOLS[0]),loss_abs=abs(s[1]-ref[1]),
                     carry=reduce_pairs(s[2],ref[2],ATOLS[2]),gradient=reduce_pairs(s[4],ref[4],ATOLS[1]),
                     updated_weights=reduce_pairs(s[5],ref[5],ATOLS[3]),
                     resumed_logits=reduce_pairs([s[6]],[ref[6]],ATOLS[0]),resumed_carry=reduce_pairs(s[7],ref[7],ATOLS[2]))
            out['passes']=all(q['passing'] for q in out.values() if isinstance(q,dict)) and out['loss_abs']<=2e-5
            r['table'][t][arm]=out;store();print('PARITY',t,arm,json.dumps(out),flush=True)
        if a.timings and t!=545:
            for arm,ops in ARMS.items():
                if arm!='reference' and not r['table'][t][arm]['passes']:continue
                m=tri.build('17m','H'*12,9301);m.load_state_dict(state['model']);m=m.to(device);m.train()
                opt=torch.optim.AdamW(m.parameters());opt.load_state_dict(copy.deepcopy(state['optimizer']))
                for group in opt.param_groups:group['fused']=gpu;group['foreach']=False
                def train():
                    opt.zero_grad(set_to_none=True);o=m(batch[:,:-1])
                    loss=F.cross_entropy(o.flatten(0,1),batch[:,1:].reshape(-1));loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
                with implementation(ops):
                    for _ in range(3):train()
                    sync()
                    if gpu:torch.cuda.reset_peak_memory_stats()
                    ts=[]
                    for _ in range(a.timings):
                        tick=time.perf_counter();train();sync();ts.append(time.perf_counter()-tick)
                r['table'][t].setdefault(arm,{}).update(timings_s=ts,median_ms=1e3*statistics.median(ts),
                    peak_torch_allocated=torch.cuda.max_memory_allocated() if gpu else None)
                store();del opt,m
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
