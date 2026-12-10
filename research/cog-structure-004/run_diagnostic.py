"""Bounded launcher for the frozen T4 numerical diagnostic; never starts fitting."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def candidate_admissible(candidate):
    flags=('native_two_update_parity','eager_exact_repeatability','identical_gradient_replay_exact')
    steps=candidate.get('steps',{})
    return (all(candidate.get(key) is True for key in flags) and set(steps)=={'1','2'}
            and all(row.get('instrumentation_eager',{}).get('pass') is True
                    and row.get('instrumentation_compiled',{}).get('pass') is True
                    for row in steps.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-jsonl',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--wall-seconds',type=int,default=1200)
    parser.add_argument('--secondary-blackwell',action='store_true',
                        help='Explicit supplemental hardware diagnostic; never original T4 reproduction')
    parser.add_argument('--test-contraction-control',action='store_true',
                        help='After baseline replay, test no-contraction and conditionally run unchanged native gate')
    args=parser.parse_args()
    if not 1<=args.wall_seconds<=1200:parser.error('Wall cap must be 1..1200 seconds')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    out=args.output_dir.resolve();start=time.monotonic()
    receipt={'status':'failed','scope':'native-only two-update isolation and captured-input replay',
             'qualification_passed':False,'full_training_started':False,
             'original_t4_workload_executed':False,
             'hardware_scope':'secondary_blackwell' if args.secondary_blackwell else 'original_t4',
             'time_limit_seconds':args.wall_seconds,'workers':{}}
    try:
        corpus='002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca'
        if sha(args.validation_jsonl)!=corpus:raise ValueError('Pinned corpus mismatch')
        receipt['corpus_sha256']=corpus
        env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        # Inspect in a child process so launch environment is already frozen
        # before CUDA initialization. No dependency installs or paid API calls.
        info=subprocess.check_output([sys.executable,'-c',
            'import json,torch;print(json.dumps({"torch":str(torch.__version__),'
            '"gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))'],
            env=env,text=True,timeout=min(60,args.wall_seconds))
        receipt['hardware']=json.loads(info)
        hardware=receipt['hardware']
        if hardware['torch']!='2.11.0+cu130':raise RuntimeError('PyTorch 2.11.0+cu130 required')
        if args.secondary_blackwell:
            if not hardware['gpu'] or 'RTX PRO 6000 Blackwell' not in hardware['gpu']:
                raise RuntimeError('Explicit supplemental RTX PRO 6000 Blackwell required')
        elif hardware['gpu']!='Tesla T4':
            raise RuntimeError('Exact failed-run Tesla T4 required')
        script=Path(__file__).with_name('native_isolation.py').resolve()
        def worker(label,arguments,worker_script=script,success='diagnostic_complete'):
            remaining=args.wall_seconds-(time.monotonic()-start)
            if remaining<=0:raise TimeoutError('Campaign wall cap exhausted')
            report=out/(label+'.json');log=out/(label+'.log')
            worker_env=dict(env,TORCHINDUCTOR_CACHE_DIR=str(out/('cache-'+label)))
            command=[sys.executable,str(worker_script),*arguments,'--output',str(report)]
            row={'command':command,'status':'failed'};receipt['workers'][label]=row
            with log.open('xb') as handle:
                try:
                    run=subprocess.run(command,env=worker_env,stdout=handle,stderr=subprocess.STDOUT,
                                       timeout=remaining,check=False)
                    row['returncode']=run.returncode
                except subprocess.TimeoutExpired:
                    row['timed_out']=True
            row['log_sha256']=sha(log)
            if report.is_file():
                row['report_sha256']=sha(report)
                data=json.loads(report.read_text());row['status']=data['status']
                row['error']=data.get('error')
            save()
            return row.get('returncode')==0 and row['status']==success
        def save():
            receipt['elapsed_seconds']=time.monotonic()-start
            (out/'CAMPAIGN.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
        if not worker('native_isolation',['--validation-jsonl',str(args.validation_jsonl.resolve())]):
            raise RuntimeError('Native diagnostic did not finish; inspect preserved log/report')
        receipt['original_t4_workload_executed']=not args.secondary_blackwell
        for step in (1,2):
            capture=out/f'native_isolation.step{step}.scan.pt'
            if not worker(f'scan_replay_step{step}',['--scan-capture',str(capture)]):
                raise RuntimeError('Captured scan replay did not finish')
        if args.test_contraction_control:
            if not worker('native_no_contraction',['--validation-jsonl',str(args.validation_jsonl.resolve()),
                                                   '--compiler-mode','no_contraction']):
                raise RuntimeError('Contraction-control diagnostic did not finish')
            candidate=json.loads((out/'native_no_contraction.json').read_text())
            clear=candidate_admissible(candidate)
            receipt['candidate_diagnostic_pass']=bool(clear)
            if clear:
                passed=worker('native_candidate_gate',['--validation-jsonl',str(args.validation_jsonl.resolve())],
                              script.with_name('qualify_compiler.py'),success='pass')
                receipt['candidate_native_gate_pass']=passed
            else:receipt['candidate_native_gate_pass']=False
        receipt['status']='diagnostic_complete'
    except Exception as error:
        receipt['error']=f'{type(error).__name__}: {error}'
    finally:
        receipt['elapsed_seconds']=time.monotonic()-start
        receipt['files']={p.name:sha(p) for p in out.iterdir()
                          if p.is_file() and p.name!='CAMPAIGN.json'}
        (out/'CAMPAIGN.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
        print(json.dumps(receipt,indent=2),flush=True)
    return 0 if receipt['status']=='diagnostic_complete' else 1


if __name__=='__main__':sys.exit(main())
