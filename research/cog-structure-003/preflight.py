"""Real validation-document FP32 numerical preflight; no quality fit.
One fresh CUDA process per arm and gain. Run on the frozen STRUCTURE-002 runtime.
The JSONL input must have one complete document per line, not joined split text.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import traceback

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'cog-structure-002'))
import runtime as rt

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def batches(path, batch, length):
    # Two consecutive LM windows from each selected document; no cross-document targets.
    rows, provenance, seen = [], [], set()
    with path.open('rb') as f:
        for line_no, line in enumerate(f, 1):
            obj = json.loads(line)
            if not isinstance(obj.get('text'), str):
                raise ValueError('Expected JSONL objects with a text field')
            data = obj['text'].encode('utf-8')
            if len(data) < 2*length+1:
                continue
            doc_hash = hashlib.sha256(data).hexdigest()
            if doc_hash in seen:
                continue
            seen.add(doc_hash)
            rows.append(list(data[:2*length+1]))
            provenance.append({'line':line_no, 'doc_sha256':doc_hash,
                               'offset':0, 'bytes':2*length+1})
            if len(rows) == batch:
                break
    if len(rows) != batch:
        raise ValueError('Not enough long validation documents; do not join unrelated documents')
    z = torch.tensor(rows, dtype=torch.long, device='cuda')
    return (z[:,:length],z[:,1:length+1]), (z[:,length:2*length],z[:,length+1:]), provenance

def cpu_tree(x):
    if isinstance(x,torch.Tensor):
        return x.detach().cpu().clone()
    if isinstance(x,dict):
        return {k:cpu_tree(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return type(x)(cpu_tree(v) for v in x)
    return x

def compare(a,b,path,report,atol,rtol):
    if isinstance(a,torch.Tensor):
        if not isinstance(b,torch.Tensor) or a.shape!=b.shape or a.dtype!=b.dtype:
            raise ValueError('Tensor metadata mismatch: '+path)
        if a.is_floating_point():
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError('Nonfinite tensor: '+path)
            diff=(a.double()-b.double()).abs()
            maxabs=diff.max().item() if diff.numel() else 0.
            rel=diff.norm().item()/max(a.double().norm().item(),1e-30)
            ok=bool(torch.allclose(a,b,atol=atol,rtol=rtol))
            report[path]={'max_abs':maxabs,'relative_l2':rel,'pass':ok}
        else:
            ok=torch.equal(a,b)
            report[path]={'exact':ok,'pass':ok}
        return ok
    if type(a)!=type(b):
        raise ValueError('Type mismatch: '+path)
    if isinstance(a,dict):
        if a.keys()!=b.keys():
            raise ValueError('Named keys mismatch: '+path)
        return all([compare(a[k],b[k],path+'/'+str(k),report,atol,rtol) for k in a])
    if isinstance(a,(tuple,list)):
        if len(a)!=len(b):
            raise ValueError('Sequence mismatch: '+path)
        return all([compare(x,y,path+'/'+str(i),report,atol,rtol) for i,(x,y) in enumerate(zip(a,b))])
    ok=a==b
    report[path]={'exact':ok,'pass':ok}
    return ok

def parameter_delta(before, after):
    return {k: after[k].double() - before[k].double()
            for k in before if before[k].is_floating_point()}

def predictions(a,b,path,report):
    mismatch=int(a.argmax(-1).ne(b.argmax(-1)).sum())
    report[path]={'mismatches':mismatch,'positions':a.numel()//a.shape[-1],
                  'pass':mismatch==0}
    return mismatch==0

def optimizer(model,args):
    return torch.optim.AdamW(model.parameters(),lr=args.lr,betas=(.9,.95),eps=1e-8,weight_decay=.1,fused=False,foreach=False)

def make(args):
    model=rt.build(args.arm,optimized=True,scale='17m',seed=args.seed).cuda()
    if args.arm!='native':
        with torch.no_grad():
            for block in model.blocks:
                block.angle_gain.fill_(args.gain)
    return model

def update(model,opt,xy):
    model.train()
    opt.zero_grad(set_to_none=True)
    x,y=xy
    logits,state=model(x,carry=True)
    loss=F.cross_entropy(logits.reshape(-1,256),y.reshape(-1))
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite loss')
    loss.backward()
    grads={k:cpu_tree(p.grad) for k,p in model.named_parameters()}
    opt.step()
    torch.cuda.synchronize()
    return {'logits':cpu_tree(logits),'state':cpu_tree(state),'loss':cpu_tree(loss),
            'grads':grads,'weights':cpu_tree(model.state_dict()),'optimizer':cpu_tree(opt.state_dict())}

def run(args,first,second):
    model=make(args);opt=optimizer(model,args)
    initial=cpu_tree(model.state_dict())
    one=update(model,opt,first)
    # Check angle gradients are not merely absent; zero initialization is a real launch gate.
    if args.arm!='native':
        gains=[k for k in one['grads'] if k.endswith('angle_gain')]
        if len(gains)!=12 or not any(one['grads'][k] is not None and one['grads'][k].abs().max().item()>0 for k in gains):
            raise ValueError('No nonzero angle gain gradient')
        if not any(not torch.equal(one['weights'][k],initial[k]) for k in gains):
            raise ValueError('No angle gain update')
    # Checkpoint exact optimizer and named model order, then compare the next update after restore.
    buf=io.BytesIO()
    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),
                'names':[n for n,_ in model.named_parameters()]},buf)
    buf.seek(0)
    saved=torch.load(buf,map_location='cpu',weights_only=True)
    two=update(model,opt,second)
    restored=make(args)
    if saved['names']!=[n for n,_ in restored.named_parameters()]:
        raise ValueError('Parameter order changed during restore')
    restored.load_state_dict(saved['model'],strict=True)
    ropt=optimizer(restored,args);ropt.load_state_dict(saved['optimizer'])
    two_restored=update(restored,ropt,second)
    # Use the post-update model for inference checks, including a serialized carried state.
    model.eval()
    x,_=first
    cut=x.size(1)//2
    with torch.no_grad():
        full,fullstate=model(x,carry=True)
        left,leftstate=model(x[:,:cut],carry=True)
        sb=io.BytesIO()
        torch.save(cpu_tree(leftstate),sb);sb.seek(0)
        carry=torch.load(sb,map_location='cuda',weights_only=True)
        right,rightstate=model(x[:,cut:],state=carry,carry=True)
        # The next real byte is the first target following the prefix.
        continuation=second[0][:,:1]
        dec,decstate=model(continuation,state=fullstate,carry=True)
        ref,refstate=model(torch.cat((x,continuation),dim=1),carry=True)
    return {'initial':initial,'first':one,'next':two,'next_restored':two_restored,
            'full':cpu_tree((full,fullstate)),
            'split':cpu_tree((torch.cat((left,right),dim=1),rightstate)),
            'decode':cpu_tree((dec,decstate)),
            'decode_reference':cpu_tree((ref[:,-1:],refstate))}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',required=True,choices=['native','anisotropic','rotation'])
    p.add_argument('--gain',type=float,required=True,choices=[0.,.2])
    p.add_argument('--validation-jsonl',type=Path,required=True)
    p.add_argument('--sha256',required=True)
    p.add_argument('--corpus-revision',required=True)
    p.add_argument('--batch',type=int,required=True)
    p.add_argument('--length',type=int,required=True)
    p.add_argument('--seed',type=int,default=9301)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--output',type=Path,required=True)
    # Provisional FP32 numerical tolerances; freeze before executing all arms.
    p.add_argument('--atol',type=float,default=1e-5)
    p.add_argument('--rtol',type=float,default=1e-3)
    p.add_argument('--delta-atol',type=float,default=1e-7)
    p.add_argument('--delta-rtol',type=float,default=5e-3)
    args=p.parse_args()
    if args.output.exists():p.error('Refusing to overwrite evidence')
    if (args.batch<1 or args.length<2 or not math.isfinite(args.lr) or args.lr<=0
        or not all(math.isfinite(v) and v>=0 for v in
                   (args.atol,args.rtol,args.delta_atol,args.delta_rtol))):
        p.error('Invalid batch, length or tolerances')
    if args.arm=='native' and args.gain!=0:p.error('Native has no angle gain')
    report={'status':'failed','scope':'FP32 real validation-document numerical preflight, not model quality',
            'config':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            'torch':torch.__version__,'checks':{}}
    try:
        if not torch.cuda.is_available():raise RuntimeError('CUDA required; no CPU fallback')
        report['hardware']=torch.cuda.get_device_name(0)
        torch.set_float32_matmul_precision('highest')
        torch._dynamo.config.suppress_errors=False
        actual=digest(args.validation_jsonl)
        if actual.lower()!=args.sha256.lower():raise ValueError('Corpus SHA-256 mismatch')
        report['corpus_sha256']=actual
        report['source_sha256']={str(f.relative_to(ROOT)):digest(f) for f in [
            Path(__file__).resolve(),ROOT/'cog-structure-002/runtime.py',
            ROOT/'cog-structure-001/structure.py',ROOT/'cog-lm-context-002-paired/tri_parent.py']}
        first,second,report['documents']=batches(args.validation_jsonl,args.batch,args.length)
        eager=run(args,first,second)
        torch.cuda.empty_cache()
        rt.scalar_scan=torch.compile(rt.scalar_scan,fullgraph=True)
        rt.paired_scan=torch.compile(rt.paired_scan,fullgraph=True)
        compiled=run(args,first,second)
        checks=report['checks']
        results=[]
        for k in ('initial','first','next','full','split','decode'):
            results.append(compare(eager[k],compiled[k],'eager_compiled/'+k,checks,args.atol,args.rtol))
        for k in ('first','next'):
            results.append(predictions(eager[k]['logits'],compiled[k]['logits'],
                                       'predictions/eager_compiled/'+k,checks))
        for step, prior in (('first','initial'),('next','first')):
            def changes(r):
                before=r[prior] if prior=='initial' else r[prior]['weights']
                return parameter_delta(before,r[step]['weights'])
            results.append(compare(changes(eager),changes(compiled),'adamw_delta/'+step,
                                   checks,args.delta_atol,args.delta_rtol))
        for label,r in [('eager',eager),('compiled',compiled)]:
            results.append(compare(r['next'],r['next_restored'],label+'/checkpoint_next_update',checks,args.atol,args.rtol))
            results.append(compare(r['full'],r['split'],label+'/carry_restore',checks,args.atol,args.rtol))
            results.append(compare(r['decode_reference'],r['decode'],
                                   label+'/decode_vs_contiguous',checks,args.atol,args.rtol))
            results.append(predictions(r['decode_reference'][0],r['decode'][0],
                                       label+'/decode_predictions',checks))
        report['status']='pass' if all(results) else 'failed'
    except Exception:
        report['error']=traceback.format_exc()
    finally:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['status'],flush=True)
    return 0 if report['status']=='pass' else 1

if __name__=='__main__':
    sys.exit(main())
