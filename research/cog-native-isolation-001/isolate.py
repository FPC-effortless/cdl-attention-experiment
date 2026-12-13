"""Fresh-process native COG isolation, using the unchanged STRUCTURE-003 update.

No architecture, optimizer, corpus or tolerance changes. No training admission.
The parent is stdlib-only; each CUDA arm runs in a new process and cache.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORPUS = '002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca'
ATOL, RTOL, DATOL, DRTOL = 1e-5, 1e-3, 1e-7, 5e-3


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def verify_sources():
    lock = json.loads((HERE / 'SOURCE_LOCK.json').read_text())
    for name, expected in lock['files'].items():
        if digest(ROOT / name) != expected:
            raise ValueError('Frozen source changed: ' + name)
    return lock


def load_runtime(strict):
    global torch, pf, ni, rt
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('CUDA was initialized before execution policy')
    torch.use_deterministic_algorithms(strict, warn_only=False)
    torch.set_float32_matmul_precision('highest')
    torch._dynamo.config.suppress_errors = False
    if str(torch.__version__) != '2.11.0+cu130':
        raise RuntimeError('Exact PyTorch 2.11.0+cu130 required; no install or fallback')
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != 'Tesla T4':
        raise RuntimeError('Original Tesla T4 required')
    sys.path.insert(0, str(ROOT / 'research/cog-structure-004'))
    import native_isolation as ni
    pf, rt = ni.pf, ni.rt
    for mod, path in ((ni, 'cog-structure-004/native_isolation.py'),
                      (pf, 'cog-structure-003/preflight.py'),
                      (rt, 'cog-structure-002/runtime.py')):
        if Path(mod.__file__).resolve() != ROOT / 'research' / path:
            raise RuntimeError('Unexpected module origin: ' + mod.__name__)


def cfg():
    return SimpleNamespace(arm='native', gain=0., seed=9301, lr=1e-4)


def rng():
    return {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}


def set_rng(state):
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state_all(state['cuda'])


def save(path, obj):
    with Path(path).open('xb') as f:
        torch.save(pf.cpu_tree(obj), f)


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def prepared_model(bundle):
    model = pf.make(cfg())
    names = [n for n, _ in model.named_parameters()]
    if names != bundle['names']:
        raise ValueError('Parameter order mismatch')
    model.load_state_dict(bundle['model'], strict=True)
    opt = pf.optimizer(model, cfg())
    opt.load_state_dict(bundle['optimizer'])
    set_rng(bundle['rng'])
    checks = {}
    pf.compare(pf.cpu_tree(model.state_dict()), bundle['model'], 'model', checks, 0, 0)
    pf.compare(pf.cpu_tree(opt.state_dict()), bundle['optimizer'], 'optimizer', checks, 0, 0)
    pf.compare(rng(), bundle['rng'], 'rng', checks, 0, 0)
    if not all(v['pass'] for v in checks.values()):
        raise ValueError('Serialized initialization did not restore exactly')
    return model, opt


def select_scan(arm):
    if arm == 'C':
        rt.scalar_scan = torch.compile(rt.scalar_scan, fullgraph=True)


def gate(a, b, path, report, atol=ATOL, rtol=RTOL):
    # Keep original eager-first argument order and add reference-relative gate.
    pf.compare(a, b, path, report, atol, rtol)


def compare_steps(a, b, initial):
    checks, exact, reference = {}, {}, {}
    for key in ('logits', 'state', 'loss', 'grads', 'weights', 'optimizer'):
        gate(a['result'][key], b['result'][key], key, checks)
        gate(a['result'][key], b['result'][key], key, exact, 0, 0)
        gate(b['result'][key], a['result'][key], key, reference)
    da = pf.parameter_delta(a['before'], a['result']['weights'])
    db = pf.parameter_delta(b['before'], b['result']['weights'])
    gate(da, db, 'delta', checks, DATOL, DRTOL)
    gate(db, da, 'delta', reference, DATOL, DRTOL)
    gate(a['rng_before'], b['rng_before'], 'rng_before', exact, 0, 0)
    gate(a['rng_after'], b['rng_after'], 'rng_after', exact, 0, 0)
    pred = ni.top_margins(a['result']['logits'], b['result']['logits'])
    for row in pred['details']:
        i, t = row['batch'], row['position']
        row.update(document=initial['documents'][i],
                   target_byte_offset=(a['step']-1)*2048+t+1,
                   target_byte=int(initial['batches'][a['step']-1][1][i,t]),
                   eager_logits=a['result']['logits'][i,t].tolist(),
                   compiled_logits=b['result']['logits'][i,t].tolist(),
                   certified_stable=row['eager_top2_gap'] > 2*row['max_logit_error'])
    return {'legacy': checks, 'reference_relative': reference,
            'exact': ni.summarize_checks(exact), 'predictions': pred,
            'pass': all(v['pass'] for v in checks.values()) and pred['mismatches']==0}


def worker(args):
    verify_sources()
    load_runtime(args.strict)
    out = args.output
    report = {'status':'failed', 'kind':args.kind, 'pid':os.getpid(),
              'hardware':torch.cuda.get_device_name(0), 'environment':ni.execution_environment(),
              'qualification_passed':False}
    try:
        if args.kind == 'prepare':
            if digest(args.validation_jsonl) != CORPUS:
                raise ValueError('Corpus mismatch')
            first, second, docs = pf.batches(args.validation_jsonl, 4, 2048)
            model = pf.make(cfg()); opt = pf.optimizer(model, cfg())
            if sum(p.numel() for p in model.parameters()) != 16996100:
                raise ValueError('Model parameter count changed')
            initial = {'model':model.state_dict(), 'optimizer':opt.state_dict(),
                       'rng':rng(), 'names':[n for n,_ in model.named_parameters()],
                       'batches':(first,second), 'documents':docs}
            save(out/'initial.pt', initial)
            report.update(initial_sha256=digest(out/'initial.pt'), documents=docs,
                          parameters=16996100, targets=16384)
        elif args.kind == 'arm':
            initial = load(out/'initial.pt')
            model,opt = prepared_model(initial)
            select_scan(args.arm)
            for step,xy in enumerate(initial['batches'],1):
                before = pf.cpu_tree(model.state_dict()); before_rng = rng()
                result = pf.update(model,opt,tuple(t.cuda() for t in xy))
                after_rng = rng()
                save(out/f'{args.arm}.step{step}.pt', {'step':step, 'before':before,
                     'result':result,'rng_before':before_rng,'rng_after':after_rng})
                if step == 1:
                    save(out/f'{args.arm}.checkpoint.pt', {'model':result['weights'],
                         'optimizer':result['optimizer'], 'rng':after_rng,
                         'names':initial['names'], 'batches':initial['batches']})
                del before,result
                gc.collect()
            report.update(arm=args.arm, initial_sha256=digest(out/'initial.pt'), optimizer_steps=2)
        elif args.kind == 'compare':
            initial=load(out/'initial.pt'); rows={}
            for step in (1,2):
                a=load(out/f'A.step{step}.pt')
                rows[str(step)]={}
                for arm in ('B','C'):
                    b=load(out/f'{arm}.step{step}.pt')
                    rows[str(step)][arm]=compare_steps(a,b,initial)
                    del b
                del a
            report['steps']=rows
            report['eager_repeat_exact']=all(r['B']['exact']['pass'] for r in rows.values())
            report['compiled_parity']=all(r['C']['pass'] for r in rows.values())
            report['failure_reproduced']=report['eager_repeat_exact'] and not report['compiled_parity']
        elif args.kind == 'restore':
            checkpoint=load(out/f'{args.arm}.checkpoint.pt')
            model,opt=prepared_model(checkpoint); select_scan(args.arm)
            result=pf.update(model,opt,tuple(t.cuda() for t in checkpoint['batches'][1]))
            original=load(out/f'{args.arm}.step2.pt')['result']; checks={}
            gate(original,result,'fresh_process_next_update',checks)
            exact={};gate(original,result,'exact',exact,0,0)
            gate(pf.parameter_delta(checkpoint['model'],original['weights']),
                 pf.parameter_delta(checkpoint['model'],result['weights']),
                 'actual_delta',checks,DATOL,DRTOL)
            pred=ni.top_margins(original['logits'],result['logits'])
            report.update(checks=checks,exact=ni.summarize_checks(exact),predictions=pred,
                          parity=all(v['pass'] for v in checks.values()) and pred['mismatches']==0)
        elif args.kind == 'trace':
            initial=load(out/'initial.pt'); model,opt=prepared_model(initial)
            impl=ni.compile_scan() if args.arm=='C' else rt.scalar_scan
            traced=ni.trace_update(cfg(),tuple(t.cuda() for t in initial['batches'][0]),
                                   impl,True,args.capture_call,model,opt)
            plain=load(out/f'{args.arm}.step1.pt'); checks={}
            gate(plain['result'],traced['one'],'instrumentation',checks,0,0)
            report['instrumentation_exact']=ni.summarize_checks(checks)
            selected=traced.pop('selected')
            selected.update(schema_version=2,step=1,corpus_sha256=CORPUS,
                            source_sha256={k.removeprefix('research/'):v for k,v in verify_sources()['files'].items()})
            save(out/f'{args.arm}.scan{args.capture_call}.pt',selected)
            if args.label in ('trace_A','trace_C'):
                save(out/f'{args.arm}.trace.pt',traced)
        elif args.kind == 'trace_compare':
            a=load(out/'A.trace.pt'); b=load(out/'C.trace.pt')
            report['contrast']=ni.contrast(a,b)
            first=report['contrast']['first_measurable_scan_difference']
            report['first_differing_scan_call']=None if first is None else first['index']
            report['scope']='First observed boundary only; no attribution to a fused compiler operation'
        elif args.kind == 'optimizer':
            initial=load(out/'initial.pt'); a=load(out/'A.step1.pt'); b=load(out/'C.step1.pt')
            results=[]
            for source in (a,a,b,b):
                results.append(ni.optimizer_replay(cfg(),initial['model'],source['result']['grads'],
                                                   initial['optimizer'],initial['names']))
            checks={}
            gate(results[0],results[1],'O1_O2',checks,0,0)
            gate(results[2],results[3],'O3_O4',checks,0,0)
            for idx,orig in ((0,a),(2,b)):
                gate(results[idx],{k:orig['result'][k] for k in ('weights','optimizer')},
                     f'original_{idx}',checks,0,0)
            delta={}
            gate(pf.parameter_delta(initial['model'],results[0]['weights']),
                 pf.parameter_delta(initial['model'],results[2]['weights']),
                 'O1_O3',delta,DATOL,DRTOL)
            report.update(identical_gradient=ni.summarize_checks(checks),checks=checks,substitution=delta)
            details={}
            for name,g in a['result']['grads'].items():
                h=b['result']['grads'][name]
                if g is None or h is None:continue
                before=initial['model'][name].double()
                d1=results[0]['weights'][name].double()-before
                d3=results[2]['weights'][name].double()-before
                bad=(d1-d3).abs()>(DATOL+DRTOL*d3.abs())
                if not bad.any():continue
                gw,hw=g.double(),h.double()
                ideal1=-1e-4*(.1*before+gw/(gw.abs()+1e-8))
                ideal3=-1e-4*(.1*before+hw/(hw.abs()+1e-8))
                idx=bad.flatten().nonzero().flatten()
                worst=idx[(d1-d3).abs().flatten()[idx].topk(min(8,len(idx))).indices]
                pos=initial['names'].index(name)
                m1=results[0]['optimizer']['state'][pos]
                m3=results[2]['optimizer']['state'][pos]
                details[name]={'failed_delta_elements':int(bad.sum()),
                    'max_gradient_error':float((gw-hw).abs().max()),
                    'reference_relative_l2':float((gw-hw).norm()/gw.norm().clamp_min(1e-30)),
                    'sign_reversals':int(((gw*hw)<0).sum()),
                    'either_gradient_near_epsilon':int(((gw.abs()<=1e-8)|(hw.abs()<=1e-8)).sum()),
                    'moment_max_errors':{k:float((m1[k].double()-m3[k].double()).abs().max())
                                         for k in ('exp_avg','exp_avg_sq')},
                    'examples':[{'flat_index':int(j),'gradient_eager':float(gw.flatten()[j]),
                        'gradient_compiled':float(hw.flatten()[j]),
                        'ideal_delta_eager':float(ideal1.flatten()[j]),
                        'ideal_delta_compiled':float(ideal3.flatten()[j]),
                        'actual_delta_eager':float(d1.flatten()[j]),
                        'actual_delta_compiled':float(d3.flatten()[j])} for j in worst]}
            report['failing_parameters']=details
        elif args.kind == 'scan_replay':
            report.update(ni.scan_replay(SimpleNamespace(scan_capture=out/f'A.scan{args.capture_call}.pt')))
        elif args.kind == 'stability':
            initial=load(out/'initial.pt'); model=pf.make(cfg()); model.train()
            original=rt.scalar_scan; compiled=torch.compile(original,fullgraph=True)
            rows={}
            for step in (1,2):
                panels={}
                for arm in ('A','C'):
                    state=load(out/f'{arm}.step{step}.pt')['result']['weights']
                    model.load_state_dict(state,strict=True)
                    x=initial['batches'][step-1][0].cuda()
                    for mode,fn in (('eager',original),('compiled',compiled)):
                        rt.scalar_scan=fn
                        with torch.no_grad():logits,_=model(x,carry=True)
                        panels[arm+'_'+mode]=pf.cpu_tree(logits)
                rows[str(step)]={}
                for label,one,two in (('same_eager_weights','A_eager','A_compiled'),
                                      ('same_compiled_weights','C_eager','C_compiled'),
                                      ('weight_drift_eager_path','A_eager','C_eager')):
                    rows[str(step)][label]=ni.top_margins(panels[one],panels[two])
            rt.scalar_scan=original
            report['post_update_prediction_panels']=rows
        else:
            raise ValueError('Unknown worker kind')
        report['status']='complete'
    except Exception:
        report['error']=traceback.format_exc()
    write_json(out/(args.label+'.json'), report)
    return 0 if report['status']=='complete' else 1


def campaign(args):
    if not 1<=args.wall_seconds<=1200:
        raise ValueError('Wall limit must be 1..1200 seconds')
    args.output.mkdir(parents=True,exist_ok=False)
    source=verify_sources()
    start=time.monotonic(); out=args.output.resolve()
    receipt={'study_id':'COG-NATIVE-ISOLATION-001','status':'running',
             'qualification_passed':False,'full_training_started':False,
             'strict_deterministic_intervention':args.strict,'source':source,
             'workers':{},'tolerances':[ATOL,RTOL,DATOL,DRTOL]}
    def run(label,kind,arm='A',capture=0):
        remaining=args.wall_seconds-(time.monotonic()-start)
        if remaining<=0:raise TimeoutError('Campaign wall limit reached')
        env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',
                 MKL_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='0',PYTHONHASHSEED='9301',
                 TORCHINDUCTOR_CACHE_DIR=str(out/('cache-'+label)))
        cmd=[sys.executable,str(Path(__file__).resolve()),'--kind',kind,'--output',str(out),
             '--validation-jsonl',str(args.validation_jsonl.resolve()),'--arm',arm,
             '--label',label,'--capture-call',str(capture)]
        if args.strict:cmd.append('--strict')
        row={'command':cmd,'status':'running'};receipt['workers'][label]=row
        write_json(out/'CAMPAIGN.json',receipt)
        with (out/(label+'.log')).open('xb') as log:
            proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            row['pid']=proc.pid
            try:row['returncode']=proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait();row['timed_out']=True
                raise TimeoutError(label+' timed out; worker group terminated')
        row['status']='complete' if row['returncode']==0 else 'failed'
        write_json(out/'CAMPAIGN.json',receipt)
        if row['returncode']!=0:raise RuntimeError(label+' failed; see preserved log')
        p=out/(label+'.json')
        return json.loads(p.read_text()) if p.exists() else {}
    try:
        run('prepare','prepare')
        for arm in ('A','B','C'):run(arm,'arm',arm)
        result=run('compare','compare')
        receipt['initial_optimizer_steps']=6
        receipt['eager_repeat_exact']=result['eager_repeat_exact']
        receipt['compiled_parity']=result['compiled_parity']
        if not result['eager_repeat_exact']:
            receipt['status']='blocked_eager_nondeterminism'
        else:
            for arm in ('A','C'):run('restore_'+arm,'restore',arm)
            if result['failure_reproduced']:
                run('optimizer','optimizer')
                for arm in ('A','C'):run('trace_'+arm,'trace',arm)
                trace=run('trace_compare','trace_compare')
                call=trace['first_differing_scan_call']
                receipt['first_differing_scan_call']=call
                if call is not None and call!=0:
                    run('suspect_capture','trace','A',call)
                if call is not None:
                    run('scan_replay','scan_replay',capture=call)
                run('stability','stability')
            receipt['status']='diagnostic_complete'
    except Exception:
        receipt['status']='incomplete';receipt['error']=traceback.format_exc()
    finally:
        receipt['elapsed_seconds']=time.monotonic()-start
        receipt['files']={p.name:{'sha256':digest(p),'bytes':p.stat().st_size} for p in out.iterdir()
                          if p.is_file() and p.name!='CAMPAIGN.json'}
        write_json(out/'CAMPAIGN.json',receipt)
        print(json.dumps(receipt,indent=2),flush=True)
    return 0 if receipt['status']=='diagnostic_complete' else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation-jsonl',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--wall-seconds',type=int,default=1200)
    p.add_argument('--strict',action='store_true')
    p.add_argument('--kind',default='campaign')
    p.add_argument('--arm',choices=['A','B','C'],default='A')
    p.add_argument('--label',default='worker')
    p.add_argument('--capture-call',type=int,default=0)
    args=p.parse_args()
    return campaign(args) if args.kind=='campaign' else worker(args)


if __name__=='__main__':
    sys.exit(main())
