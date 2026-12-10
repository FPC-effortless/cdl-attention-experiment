"""STRUCTURE-004: native-only real-document two-update diagnostic.
Not a replacement for the unchanged STRUCTURE-003 qualification gate.
"""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import platform
import sys
import traceback
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'cog-structure-003'))
import preflight as pf
from scan_oracle import serial_scalar_scan, analytic_scalar_vjp
from tensor_capture import tensor_metadata, restore_tensor
rt = pf.rt

CORPUS = '002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca'
REVISION = 'b08601e04326c79dfdd32d625aee71d232d685c3'
ATOL, RTOL = 1e-5, 1e-3
DELTA_ATOL, DELTA_RTOL = 1e-7, 5e-3

def compile_scan(mode='default'):
    if mode=='default':return torch.compile(rt.scalar_scan,fullgraph=True)
    if mode=='no_contraction':
        # PyTorch 2.11 Triton codegen sets enable_fp_fusion to the inverse
        # of this option. This is a labeled intervention, never a silent fallback.
        return torch.compile(rt.scalar_scan,fullgraph=True,options={'emulate_precision_casts':True})
    if mode=='aot_eager':return torch.compile(rt.scalar_scan,backend='aot_eager',fullgraph=True)
    raise ValueError('Unknown compiler mode: '+mode)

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

def trace_update(args, first, impl, capture, replay_call, model=None, opt=None,
                 instrument=True):
    """Outside-compiler probes only; capture actual real-data tensors, not fabricated inputs."""
    original = rt.scalar_scan
    scans, layers, selected = [], {}, {}
    def wrapped(z,a,s=None,reverse=True):
        index = len(scans)
        entry = {'z':pf.cpu_tree(z),'a':pf.cpu_tree(a),'s':pf.cpu_tree(s)}
        y,last = impl(z,a,s,reverse)
        if index==replay_call and capture:
            # last is derived from the raw sequence inside scalar_scan. A hook
            # on that raw sequence includes last's cotangent, so replaying both
            # would count it twice. Clone only the public sequence edge to
            # capture its direct cotangent separately. Exact instrumentation
            # controls below check that this probe has not changed the update.
            y=y.clone()
        entry.update(y=pf.cpu_tree(y),last=pf.cpu_tree(last))
        scans.append(entry)
        if index == replay_call and capture:
            selected.update(index=index,z=entry['z'],a=entry['a'],s=entry['s'],
                            reverse=reverse,layouts={k:None if v is None else tensor_metadata(v)
                            for k,v in {'z':z,'a':a,'s':s,'y':y,'last':last}.items()})
            for key, tensor in [('dy',y),('dlast',last)]:
                if tensor.requires_grad:
                    def record(g,key=key):
                        selected[key]=pf.cpu_tree(g)
                        selected['layouts'][key]=tensor_metadata(g)
                    tensor.register_hook(record)
        return y,last
    own_model=model is None
    hooks = []
    try:
        rt.scalar_scan = wrapped if instrument else impl
        if own_model:model = pf.make(args)
        if opt is None:opt=pf.optimizer(model,args)
        if instrument:
            for i, block in enumerate(model.blocks):
                def hook(module, inputs, output, i=i):
                    layers[str(i)] = pf.cpu_tree(output)
                hooks.append(block.register_forward_hook(hook))
        initial = pf.cpu_tree(model.state_dict())
        optimizer_before=pf.cpu_tree(opt.state_dict())
        names=[n for n,_ in model.named_parameters()]
        one = pf.update(model,opt,first)
        if selected and 'dlast' not in selected:
            selected['dlast']=torch.zeros_like(selected['z'][:,-1])
            selected['layouts']['dlast']=tensor_metadata(selected['dlast'])
            selected['terminal_cotangent_used']=False
        elif selected:selected['terminal_cotangent_used']=True
        return {'initial':initial,'optimizer_before':optimizer_before,'names':names,
                'one':one,'scans':scans,'layers':layers,'selected':selected}
    finally:
        for h in hooks:h.remove()
        rt.scalar_scan = original
        if own_model:del model,opt
        gc.collect()
        torch.cuda.empty_cache()

def contrast(a,b,probes=True):
    report={'initial':{},'ordinary':{},'adamw_delta':{},'scan_calls':[],
            'layer_outputs':{},'gradient_detail':{}}
    pf.compare(a['initial'],b['initial'],'initial',report['initial'],0,0)
    for k in ('logits','state','loss','grads','weights','optimizer'):
        pf.compare(a['one'][k],b['one'][k],k,report['ordinary'],ATOL,RTOL)
    da=pf.parameter_delta(a['initial'],a['one']['weights'])
    db=pf.parameter_delta(b['initial'],b['one']['weights'])
    pf.compare(da,db,'delta',report['adamw_delta'],DELTA_ATOL,DELTA_RTOL)
    report['predictions']=top_margins(a['one']['logits'],b['one']['logits'])
    exact={}
    pf.compare(a['one'],b['one'],'update',exact,0,0)
    report['exact_update']=summarize_checks(exact)
    report['first_measurable_scan_difference']=None
    if probes:
        if len(a['scans'])!=len(b['scans']):raise RuntimeError('Scan call count differs')
        for i,(x,y) in enumerate(zip(a['scans'],b['scans'])):
            c={}
            pf.compare(x,y,str(i),c,ATOL,RTOL)
            report['scan_calls'].append(c)
            e={};pf.compare(x,y,str(i),e,0,0)
            if report['first_measurable_scan_difference'] is None and not all(v['pass'] for v in e.values()):
                report['first_measurable_scan_difference']={'index':i,'exact_checks':e,
                    'interpretation':'Earliest observed scan boundary, not proof of the originating operation'}
        pf.compare(a['layers'],b['layers'],'layers',report['layer_outputs'],ATOL,RTOL)
    for k,g in a['one']['grads'].items():
        h=b['one']['grads'][k]
        if g is None or h is None:continue
        d=da[k];e=db[k]
        bad=(d-e).abs()>(DELTA_ATOL+DELTA_RTOL*e.abs())
        if not bad.any():continue
        # Separate gradient sign changes, near-epsilon values, and update magnitude.
        x=g[bad].double();y=h[bad].double()
        flat=bad.flatten().nonzero().flatten()
        worst=flat[(d-e).abs().flatten()[flat].topk(min(8,len(flat))).indices]
        report['gradient_detail'][k]={
            'elements':int(g.numel()),'failed_delta_elements':int(bad.sum()),
            'gradient_sign_reversals':int(((x*y)<0).sum()),
            'either_gradient_abs_le_adam_eps':int(((x.abs()<=1e-8)|(y.abs()<=1e-8)).sum()),
            'max_gradient_difference':float((x-y).abs().max()),
            'max_update_difference':float((d[bad]-e[bad]).abs().max()),
            'examples':[{'flat_index':int(j),'gradient_eager':float(g.flatten()[j]),
                         'gradient_other':float(h.flatten()[j]),'delta_eager':float(d.flatten()[j]),
                         'delta_other':float(e.flatten()[j])} for j in worst]}
    report['parity']=summarize_checks({**report['ordinary'],**report['adamw_delta'],
        'predictions':{'pass':report['predictions']['mismatches']==0}})
    return report

def summarize_checks(checks):
    failed=[k for k,v in checks.items() if not v['pass']]
    return {'checks':len(checks),'failed':len(failed),'failed_names':failed,'pass':not failed}

def optimizer_replay(args, initial, grads, optimizer_before=None, names=None):
    model=pf.make(args)
    model.load_state_dict(initial,strict=True)
    opt=pf.optimizer(model,args)
    if names is not None and names!=[n for n,_ in model.named_parameters()]:
        raise ValueError('Optimizer replay parameter order changed')
    if optimizer_before is not None:opt.load_state_dict(copy.deepcopy(optimizer_before))
    for k,p in model.named_parameters():
        p.grad=None if grads[k] is None else grads[k].to(p.device).clone()
    opt.step()
    torch.cuda.synchronize()
    result={'weights':pf.cpu_tree(model.state_dict()),'optimizer':pf.cpu_tree(opt.state_dict())}
    del model,opt
    return result

def instrumentation_control(cfg,xy,impl,traced):
    model=pf.make(cfg)
    try:
        model.load_state_dict(traced['initial'],strict=True)
        opt=pf.optimizer(model,cfg)
        opt.load_state_dict(copy.deepcopy(traced['optimizer_before']))
        plain=trace_update(cfg,xy,impl,False,0,model,opt,instrument=False)
        checks={}
        pf.compare(traced['one'],plain['one'],'instrumented_vs_plain_exact',checks,0,0)
        return summarize_checks(checks)
    finally:
        del model
        gc.collect();torch.cuda.empty_cache()

def scan_replay(args):
    """Separate process: identical captured operands/cotangent, different scan backends."""
    saved=torch.load(args.scan_capture,map_location='cpu',weights_only=True)
    if saved.get('schema_version')!=2:raise ValueError('Expected version-2 capture with layouts and provenance')
    if saved.get('corpus_sha256')!=CORPUS:raise ValueError('Capture corpus mismatch')
    if 'dy' not in saved:raise ValueError('Missing real loss cotangent')
    for path in ('cog-structure-003/preflight.py','cog-structure-002/runtime.py',
                 'cog-structure-001/structure.py','cog-lm-context-002-paired/tri_parent.py'):
        if saved.get('source_sha256',{}).get(path)!=pf.digest(ROOT/path):
            raise ValueError('Captured dependency changed: '+path)
    def run(fn, dtype=torch.float32, reverse=True):
        def restore(key,grad=False):
            return None if saved[key] is None else restore_tensor(saved[key],saved['layouts'][key],
                       device='cuda',dtype=dtype,requires_grad=grad)
        z,a,s=restore('z',True),restore('a',True),restore('s',True)
        dy,dlast=restore('dy'),restore('dlast')
        y,last=fn(z,a,s,reverse)
        inputs=(z,a) if s is None else (z,a,s)
        grads=torch.autograd.grad((y,last),inputs,(dy,dlast))
        return pf.cpu_tree({'y':y,'last':last,'dz':grads[0],'da':grads[1],
                            'ds':None if s is None else grads[2]})
    eager=run(rt.scalar_scan)
    auto=run(rt.scalar_scan,reverse=False)
    compiled=run(compile_scan())
    no_contraction=run(compile_scan('no_contraction'))
    aot=run(compile_scan('aot_eager'))
    serial=run(serial_scalar_scan)
    wide=run(rt.scalar_scan,dtype=torch.float64,reverse=False)
    oracle=run(serial_scalar_scan,dtype=torch.float64)
    analytic=analytic_scalar_vjp(saved['z'].double(),saved['a'].double(),
            None if saved['s'] is None else saved['s'].double(),saved['dy'].double(),saved['dlast'].double())
    checks={}
    for name,x in [('eager_custom',eager),('compiled_custom',compiled),
                   ('compiled_no_contraction',no_contraction),('aot_eager',aot),
                   ('autograd_hierarchy',auto),('serial_fp32',serial),('hierarchy_fp64',wide)]:
        promoted={k:None if v is None else v.double() for k,v in x.items()}
        pf.compare(promoted,oracle,name+'/vs_serial_fp64',checks,ATOL,RTOL)
    pf.compare(eager,compiled,'eager_compiled',checks,ATOL,RTOL)
    pf.compare(eager,no_contraction,'eager_no_contraction',checks,ATOL,RTOL)
    pf.compare(eager,aot,'eager_aot_eager',checks,ATOL,RTOL)
    exact={}
    for label,result in [('default',compiled),('no_contraction',no_contraction),('aot_eager',aot)]:
        pf.compare(eager,result,label,exact,0,0)
    pf.compare(eager,auto,'reverse_autograd',checks,ATOL,RTOL)
    pf.compare({k:oracle[k] for k in ('dz','da','ds')},
               dict(zip(('dz','da','ds'),analytic)), 'oracle_autograd_vs_analytic',checks,1e-11,1e-9)
    return {'status':'diagnostic_complete','scope':'captured-input scan replay only',
            'qualification_passed':False,'layouts':saved['layouts'],'capture_provenance':{
                k:saved[k] for k in ('corpus_sha256','step','index','reverse','source_sha256')},
            'layout_scope':'Per-tensor strides and offsets; cross-tensor storage aliasing is not reconstructed',
            'checks':checks,'exact_vs_eager':exact,'parity':summarize_checks(checks),
            'compiler_controls':{'default':{},'no_contraction':{'emulate_precision_casts':True},
                                 'aot_eager':{'backend':'aot_eager'}}}

def execution_environment():
    return {'python':platform.python_version(),'torch':str(torch.__version__),
            'cuda_version':torch.version.cuda,'threads':torch.get_num_threads(),
            'matmul_precision':torch.get_float32_matmul_precision(),
            'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
            'cuda_matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,
            'environment':{k:os.environ.get(k) for k in ('CUBLAS_WORKSPACE_CONFIG',
                'OMP_NUM_THREADS','MKL_NUM_THREADS','TORCHINDUCTOR_CACHE_DIR')}}

def run_native(args,report):
    if pf.digest(args.validation_jsonl)!=CORPUS:raise ValueError('Corpus checksum mismatch')
    first,second,report['documents']=pf.batches(args.validation_jsonl,4,2048)
    cfg=SimpleNamespace(arm='native',gain=0.,seed=9301,lr=1e-4)
    # The unchanged update routine is used throughout. Models stay resident,
    # but only one forward/backward graph is live. Host traces are compared and
    # discarded per step, rather than retaining both full sequences at once.
    models={name:pf.make(cfg) for name in ('eager','repeat','compiled')}
    report['parameter_count']=sum(p.numel() for p in models['eager'].parameters())
    if report['parameter_count']!=16996100:raise ValueError('Frozen native parameter count changed')
    initial={}
    for name in ('repeat','compiled'):
        pf.compare(pf.cpu_tree(models['eager'].state_dict()),pf.cpu_tree(models[name].state_dict()),
                   name,initial,0,0)
    report['initial_alignment']=summarize_checks(initial)
    if not report['initial_alignment']['pass']:raise ValueError('Native initialization differs')
    opts={name:pf.optimizer(m,cfg) for name,m in models.items()}
    compiled_fn=compile_scan(args.compiler_mode)
    report['steps']={}
    for step,xy in enumerate((first,second),1):
        print('native diagnostic step',step,flush=True)
        eager=trace_update(cfg,xy,rt.scalar_scan,True,args.capture_call,models['eager'],opts['eager'])
        selected=eager.pop('selected')
        if 'dy' not in selected:raise RuntimeError('Capture call missing or no cotangent')
        selected.update(schema_version=2,step=step,corpus_sha256=CORPUS,
                        source_sha256=report['source_sha256'])
        capture=args.output.with_suffix(f'.step{step}.scan.pt')
        with capture.open('xb') as handle:torch.save(selected,handle)
        row={'capture_file':capture.name,'capture_sha256':pf.digest(capture)}
        del selected
        repeated=trace_update(cfg,xy,rt.scalar_scan,False,args.capture_call,models['repeat'],opts['repeat'])
        row['eager_repeat']=contrast(eager,repeated)
        del repeated
        compiled=trace_update(cfg,xy,compiled_fn,False,args.capture_call,models['compiled'],opts['compiled'])
        row['eager_compiled']=contrast(eager,compiled)
        row['instrumentation_eager']=instrumentation_control(cfg,xy,rt.scalar_scan,eager)
        row['instrumentation_compiled']=instrumentation_control(cfg,xy,compiled_fn,compiled)
        # Replay the precise incoming model and optimizer state, including the
        # nonempty Adam moments on step two. Identical-gradient replays isolate
        # optimizer execution; swapped-gradient replay also freezes its state.
        before=eager['initial'];g=eager['one']['grads'];h=compiled['one']['grads']
        kwargs={'optimizer_before':eager['optimizer_before'],'names':eager['names']}
        r1=optimizer_replay(cfg,before,g,**kwargs)
        r2=optimizer_replay(cfg,before,g,**kwargs)
        r3=optimizer_replay(cfg,before,h,**kwargs)
        checks={}
        pf.compare(r1,r2,'same_gradient_exact',checks,0,0)
        pf.compare({k:eager['one'][k] for k in ('weights','optimizer')},r1,
                   'eager_original_exact',checks,0,0)
        pf.compare(pf.parameter_delta(before,r1['weights']),pf.parameter_delta(before,r3['weights']),
                   'different_gradient_same_incoming_state_delta',checks,DELTA_ATOL,DELTA_RTOL)
        del r1,r2,r3
        r4=optimizer_replay(cfg,compiled['initial'],h,compiled['optimizer_before'],compiled['names'])
        pf.compare({k:compiled['one'][k] for k in ('weights','optimizer')},r4,
                   'compiled_original_exact',checks,0,0)
        row['optimizer_replay']=checks
        report['steps'][str(step)]=row
        del eager,compiled,r4,before,g,h,kwargs
        gc.collect();torch.cuda.empty_cache()
        # Preserve a progress receipt even if a later step or replay fails.
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    report['status']='diagnostic_complete'
    report['native_two_update_parity']=all(
        row['eager_compiled']['parity']['pass'] for row in report['steps'].values())
    report['eager_exact_repeatability']=all(
        row['eager_repeat']['exact_update']['pass'] for row in report['steps'].values())
    report['identical_gradient_replay_exact']=all(value['pass']
        for row in report['steps'].values() for name,value in row['optimizer_replay'].items()
        if name.startswith(('same_gradient_exact/','eager_original_exact/','compiled_original_exact/')))
    del models,opts

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation-jsonl',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--capture-call',type=int,default=0)
    p.add_argument('--scan-capture',type=Path,help='Replay an existing trusted diagnostic capture instead')
    p.add_argument('--compiler-mode',choices=['default','no_contraction','aot_eager'],default='default')
    args=p.parse_args()
    if args.output.exists():p.error('Refusing to overwrite output')
    if args.capture_call<0:p.error('Invalid capture call')
    if not args.scan_capture and not args.validation_jsonl:p.error('Supply pinned validation JSONL')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for step in (1,2):
        if args.output.with_suffix(f'.step{step}.scan.pt').exists():p.error('Refusing to overwrite a capture')
    report={'status':'failed','scope':'native FP32 two-update isolation; not admission',
            'qualification_passed':False,'torch':str(torch.__version__),'corpus_revision':REVISION,'corpus_sha256':CORPUS,
            'config':{'batch':4,'length':2048,'seed':9301,'scale':'17m','arm':'native',
                      'lr':1e-4,'capture_call':args.capture_call,'updates':2,'compiler_mode':args.compiler_mode},
            'tolerances':[ATOL,RTOL,DELTA_ATOL,DELTA_RTOL]}
    try:
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        torch.set_float32_matmul_precision('highest')
        torch._dynamo.config.suppress_errors=False
        report['execution_environment']=execution_environment()
        report['hardware']=torch.cuda.get_device_name(0)
        report['source_sha256']={str(f.relative_to(ROOT)):pf.digest(f) for f in [
            Path(__file__).resolve(),Path(__file__).with_name('scan_oracle.py'),
            Path(__file__).with_name('tensor_capture.py'),ROOT/'cog-structure-003/preflight.py',
            ROOT/'cog-structure-002/runtime.py',ROOT/'cog-structure-001/structure.py',
            ROOT/'cog-lm-context-002-paired/tri_parent.py']}
        if args.scan_capture:
            report['capture_sha256']=pf.digest(args.scan_capture)
            report.update(scan_replay(args))
        else:
            run_native(args,report)
    except Exception:
        report['error']=traceback.format_exc()
    finally:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return 0 if report['status']=='diagnostic_complete' else 1

if __name__=='__main__':
    sys.exit(main())
