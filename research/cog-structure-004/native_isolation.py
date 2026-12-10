"""STRUCTURE-004: native-only real-document first-update diagnostic.
Not a replacement for the unchanged STRUCTURE-003 qualification gate.
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'cog-structure-003'))
import preflight as pf
rt = pf.rt

CORPUS = '002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca'
REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
ATOL, RTOL = 1e-5, 1e-3
DELTA_ATOL, DELTA_RTOL = 1e-7, 5e-3

def stats(a, b, atol=ATOL, rtol=RTOL):
    checks = {}
    pf.compare(a, b, 'tensor', checks, atol, rtol)
    return checks['tensor']

def top_margins(a, b):
    ia, ib = a.argmax(-1), b.argmax(-1)
    bad = ia.ne(ib).nonzero()
    rows = []
    for i, t in bad.tolist():
        av, bv = a[i,t], b[i,t]
        u, v = int(ia[i,t]), int(ib[i,t])
        rows.append({'batch':i,'position':t,'eager_byte':u,'other_byte':v,
                     'eager_margin':float(av[u]-av[v]),
                     'other_margin':float(bv[v]-bv[u]),
                     'eager_top2_gap':float(av.topk(2).values.diff().abs().item()),
                     'other_top2_gap':float(bv.topk(2).values.diff().abs().item()),
                     'max_logit_error':float((av-bv).abs().max())})
    return {'positions':ia.numel(),'mismatches':len(rows),'details':rows}

def trace_update(args, first, impl, capture, replay_call):
    """Outside-compiler probes only; capture actual real-data tensors, not fabricated inputs."""
    original = rt.scalar_scan
    scans, layers, selected = [], {}, {}
    def wrapped(z,a,s=None,reverse=True):
        index = len(scans)
        entry = {'z':pf.cpu_tree(z),'a':pf.cpu_tree(a),'s':pf.cpu_tree(s)}
        y,last = impl(z,a,s,reverse)
        entry.update(y=pf.cpu_tree(y),last=pf.cpu_tree(last))
        scans.append(entry)
        if index == replay_call and capture:
            selected.update(index=index,z=entry['z'],a=entry['a'],s=entry['s'],
                            reverse=reverse,source_strides=[list(z.stride()),list(a.stride()),None if s is None else list(s.stride())])
            if y.requires_grad:
                def record(g):
                    selected['dy']=pf.cpu_tree(g)
                y.register_hook(record)
        return y,last
    rt.scalar_scan = wrapped
    model = pf.make(args)
    hooks = []
    for i, block in enumerate(model.blocks):
        def hook(module, inputs, output, i=i):
            layers[str(i)] = pf.cpu_tree(output)
        hooks.append(block.register_forward_hook(hook))
    try:
        initial = pf.cpu_tree(model.state_dict())
        one = pf.update(model,pf.optimizer(model,args),first)
        return {'initial':initial,'one':one,'scans':scans,'layers':layers,'selected':selected}
    finally:
        for h in hooks:h.remove()
        rt.scalar_scan = original
        del model
        gc.collect()
        torch.cuda.empty_cache()

def contrast(a,b):
    report={'initial':{},'ordinary':{},'adamw_delta':{},'scan_calls':[],
            'layer_outputs':{},'gradient_detail':{}}
    pf.compare(a['initial'],b['initial'],'initial',report['initial'],0,0)
    for k in ('logits','state','loss','grads','weights','optimizer'):
        pf.compare(a['one'][k],b['one'][k],k,report['ordinary'],ATOL,RTOL)
    da=pf.parameter_delta(a['initial'],a['one']['weights'])
    db=pf.parameter_delta(b['initial'],b['one']['weights'])
    pf.compare(da,db,'delta',report['adamw_delta'],DELTA_ATOL,DELTA_RTOL)
    report['predictions']=top_margins(a['one']['logits'],b['one']['logits'])
    if len(a['scans'])!=len(b['scans']):raise RuntimeError('Scan call count differs')
    for i,(x,y) in enumerate(zip(a['scans'],b['scans'])):
        c={}
        pf.compare(x,y,str(i),c,ATOL,RTOL)
        report['scan_calls'].append(c)
    pf.compare(a['layers'],b['layers'],'layers',report['layer_outputs'],ATOL,RTOL)
    for k,g in a['one']['grads'].items():
        h=b['one']['grads'][k]
        if g is None or h is None:continue
        d=da[k];e=db[k]
        bad=(d-e).abs()>(DELTA_ATOL+DELTA_RTOL*e.abs())
        if not bad.any():continue
        # Separate gradient sign changes, near-epsilon values, and update magnitude.
        x=g[bad].double();y=h[bad].double()
        report['gradient_detail'][k]={
            'elements':int(g.numel()),'failed_delta_elements':int(bad.sum()),
            'gradient_sign_reversals':int(((x*y)<0).sum()),
            'either_gradient_abs_le_adam_eps':int(((x.abs()<=1e-8)|(y.abs()<=1e-8)).sum()),
            'max_gradient_difference':float((x-y).abs().max()),
            'max_update_difference':float((d[bad]-e[bad]).abs().max())}
    return report

def optimizer_replay(args, initial, grads):
    model=pf.make(args)
    model.load_state_dict(initial,strict=True)
    opt=pf.optimizer(model,args)
    for k,p in model.named_parameters():
        p.grad=None if grads[k] is None else grads[k].to(p.device).clone()
    opt.step()
    torch.cuda.synchronize()
    result=pf.cpu_tree(model.state_dict())
    del model,opt
    return result

def scan_replay(args):
    """Separate process: identical captured operands/cotangent, different scan backends."""
    saved=torch.load(args.scan_capture,map_location='cpu',weights_only=True)
    if saved['s'] is not None:raise ValueError('Select a scan with empty incoming state for this replay')
    if 'dy' not in saved:raise ValueError('Missing real loss cotangent')
    def run(fn, dtype=torch.float32, reverse=True):
        z=saved['z'].to('cuda',dtype=dtype).requires_grad_(True)
        a=saved['a'].to('cuda',dtype=dtype).requires_grad_(True)
        dy=saved['dy'].to('cuda',dtype=dtype)
        y,_=fn(z,a,None,reverse)
        dz,da=torch.autograd.grad(y,(z,a),dy)
        return pf.cpu_tree({'y':y,'dz':dz,'da':da})
    eager=run(rt.scalar_scan)
    auto=run(rt.scalar_scan,reverse=False)
    compiled=run(torch.compile(rt.scalar_scan,fullgraph=True))
    wide=run(rt.scalar_scan,dtype=torch.float64,reverse=False)
    # FP64 is a higher-precision hierarchy reference, not an independent serial oracle.
    wide={k:v.float() for k,v in wide.items()}
    checks={}
    for name,x,y in [('eager_compiled',eager,compiled),('reverse_autograd',eager,auto),
                     ('eager_fp64',wide,eager),('compiled_fp64',wide,compiled)]:
        pf.compare(x,y,name,checks,ATOL,RTOL)
    return {'status':'diagnostic_complete','scope':'captured-input scan replay only',
            'source_strides':saved['source_strides'],'checks':checks}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation-jsonl',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--capture-call',type=int,default=0)
    p.add_argument('--scan-capture',type=Path,help='Replay an existing trusted diagnostic capture instead')
    args=p.parse_args()
    if args.output.exists():p.error('Refusing to overwrite output')
    if args.capture_call<0:p.error('Invalid capture call')
    if not args.scan_capture and not args.validation_jsonl:p.error('Supply pinned validation JSONL')
    report={'status':'failed','scope':'native FP32 first-update isolation; not admission',
            'torch':torch.__version__,'corpus_revision':REVISION,'corpus_sha256':CORPUS,
            'tolerances':[ATOL,RTOL,DELTA_ATOL,DELTA_RTOL]}
    try:
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        torch.set_float32_matmul_precision('highest')
        torch._dynamo.config.suppress_errors=False
        report['hardware']=torch.cuda.get_device_name(0)
        report['source_sha256']={str(f.relative_to(ROOT)):pf.digest(f) for f in [
            Path(__file__).resolve(),ROOT/'cog-structure-003/preflight.py',
            ROOT/'cog-structure-002/runtime.py',ROOT/'cog-structure-001/structure.py',
            ROOT/'cog-lm-context-002-paired/tri_parent.py']}
        if args.scan_capture:
            report['capture_sha256']=pf.digest(args.scan_capture)
            report.update(scan_replay(args))
        else:
            if pf.digest(args.validation_jsonl)!=CORPUS:raise ValueError('Corpus checksum mismatch')
            first,_,report['documents']=pf.batches(args.validation_jsonl,4,2048)
            cfg=SimpleNamespace(arm='native',gain=0.,seed=9301,lr=1e-4)
            eager=trace_update(cfg,first,rt.scalar_scan,True,args.capture_call)
            capture=args.output.with_suffix('.scan.pt')
            if capture.exists():raise FileExistsError(capture)
            if 'dy' not in eager['selected']:raise RuntimeError('Capture call missing or no cotangent')
            torch.save(eager['selected'],capture)
            report['capture_sha256']=pf.digest(capture)
            repeated=trace_update(cfg,first,rt.scalar_scan,False,args.capture_call)
            report['eager_repeat']=contrast(eager,repeated)
            del repeated
            compiled=trace_update(cfg,first,torch.compile(rt.scalar_scan,fullgraph=True),False,args.capture_call)
            report['eager_compiled']=contrast(eager,compiled)
            # All optimizer executions here remain eager; feed identical or different captured gradients.
            initial=eager['initial'];g=eager['one']['grads'];h=compiled['one']['grads']
            r1=optimizer_replay(cfg,initial,g)
            r2=optimizer_replay(cfg,initial,g)
            r3=optimizer_replay(cfg,initial,h)
            checks={}
            pf.compare(r1,r2,'same_gradient_exact',checks,0,0)
            pf.compare(eager['one']['weights'],r1,'eager_original_exact',checks,0,0)
            pf.compare(compiled['one']['weights'],r3,'compiled_original_exact',checks,0,0)
            pf.compare(pf.parameter_delta(initial,r1),pf.parameter_delta(initial,r3),
                       'different_gradient_delta',checks,DELTA_ATOL,DELTA_RTOL)
            report['optimizer_replay']=checks
            report['status']='diagnostic_complete'
    except Exception:
        report['error']=traceback.format_exc()
    finally:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return 0 if report['status']=='diagnostic_complete' else 1

if __name__=='__main__':
    sys.exit(main())
