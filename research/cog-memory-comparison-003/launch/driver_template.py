"""Private bounded Kaggle execution; source bytes are frozen by build_launch.py."""
import base64,concurrent.futures,gzip,hashlib,json,os,signal,subprocess,sys,threading,time,traceback,zipfile
from pathlib import Path

PAYLOAD_BASE64='__PAYLOAD_BASE64__'
PAYLOAD_SHA256='__PAYLOAD_SHA256__'
ROOT=Path('/kaggle/temp/cog-memory-compare-003-source')
OUT=Path('/kaggle/working/cog-memory-compare-003')
EXPECTED_CHECKPOINT='54f5195d2f7f9b09055810f10a1f4eb1e2d81ce983939ec1bccb0963093305e9'
EXPECTED_TAPE='6f77f51e4a9f1bbfe1a9ee43c57af97ad5e7f3a819a2ed324510f5ce63894915'
EXPECTED_MANIFEST='cc686a89e123bd8c6e0f6ddb0b6efab64655a1e2f35909d14f328c4dc10106e0'
SEED=9401;TOTAL_STEPS=8192;STAGE_STEPS=2048
SOFT_SECONDS=15300;HARD_SECONDS=15900
START_MONOTONIC=time.monotonic();START_UNIX=time.time()
OUT.mkdir(parents=True,exist_ok=True)
LOCK=threading.Lock();STOP=threading.Event();PROCESSES={}
STATUS={'study':'cog-native-memory-compare-003-9401','phase':'setup','source_payload_sha256':PAYLOAD_SHA256,
 'start_unix':START_UNIX,'provider_timeout_seconds':16200,'soft_deadline_seconds':SOFT_SECONDS,
 'hard_deadline_seconds':HARD_SECONDS,'arms':['original','independent','pairs','wider'],
 'continuation_seed':SEED,'pretraining_seeds':[8242],'steps_per_arm':TOTAL_STEPS,
 'targets_per_arm':TOTAL_STEPS*4096,'stage_steps':STAGE_STEPS,'pair_projection':'factorized',
 'schedule':{'gpu0':['original','pairs'],'gpu1':['independent','wider']},'workers':{},'jobs_launched_by_this_kernel':0}

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write_status(**changes):
 with LOCK:
  STATUS.update(changes);STATUS['wall_seconds']=time.monotonic()-START_MONOTONIC
  temporary=OUT/'status.json.tmp';temporary.write_text(json.dumps(STATUS,indent=2)+'\n');temporary.replace(OUT/'status.json')

def record_worker(key,value):
 with LOCK:STATUS['workers'][key]=value
 write_status()

def stop_handler(signum,frame):
 STOP.set()

signal.signal(signal.SIGTERM,stop_handler);signal.signal(signal.SIGINT,stop_handler)

def safe_extract():
 compressed=base64.b64decode(PAYLOAD_BASE64)
 assert hashlib.sha256(compressed).hexdigest()==PAYLOAD_SHA256
 payload=json.loads(gzip.decompress(compressed))
 for name,contents in payload.items():
  relative=Path(name)
  if relative.is_absolute() or '..' in relative.parts:raise ValueError('unsafe source path')
  dest=ROOT/relative;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(contents)
 receipt={name:sha(ROOT/name) for name in payload}
 (OUT/'source_hashes.json').write_text(json.dumps(receipt,indent=2)+'\n')
 # Keep executed source in persistent kernel output for independent recovery.
 with zipfile.ZipFile(OUT/'executed_source.zip','w',zipfile.ZIP_DEFLATED) as z:
  for name in payload:z.write(ROOT/name,name)

def checkpoint_from_mount():
 candidates=list(Path('/kaggle/input').rglob('cog-8242.resume.pt'))
 good=[p for p in candidates if p.stat().st_size==46253693 and sha(p)==EXPECTED_CHECKPOINT]
 if len(good)!=1:raise RuntimeError(f'Expected one exact source checkpoint mount; got {len(good)}')
 return good[0]

def setup_timeout(maximum):
 remaining=SOFT_SECONDS-(time.monotonic()-START_MONOTONIC)-120
 if STOP.is_set() or remaining<=0:raise RuntimeError('setup exceeded execution budget or was stopped')
 return min(maximum,remaining)

def fetch(url,destination):
 subprocess.run(['curl','-fLsS','--retry','2','--max-time','300',url,'-o',str(destination)],check=True,timeout=setup_timeout(900))

def prepare_data(env):
 study=ROOT/'cog040_memory_compare_003';recovery=study/'training_recovery'
 pack=recovery/'source/packer';data=ROOT/'packed'
 base='https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/'
 tokenizer='https://huggingface.co/roneneldan/TinyStories-1M/resolve/77f1b168e219585646439073245fe87e56b3023e/tokenizer.json'
 fetch(tokenizer,pack/'tokenizer.json');fetch(base+'TinyStories-valid.txt',ROOT/'valid.txt')
 write_status(phase='packing')
 with (OUT/'pack.log').open('w') as log:
  download=subprocess.Popen(['curl','-fLsS','--retry','2','--max-time','1200',base+'TinyStories-train.txt?download=true'],stdout=subprocess.PIPE,stderr=log)
  try:
   completed=subprocess.run([sys.executable,'-u',str(pack/'pack.py'),'--valid',str(ROOT/'valid.txt'),'--dest',str(data)],
     stdin=download.stdout,stdout=log,stderr=subprocess.STDOUT,env=env,timeout=setup_timeout(2400))
  finally:
   download.stdout.close()
   try:code=download.wait(timeout=30)
   except subprocess.TimeoutExpired:
    download.kill();code=download.wait()
  if code!=0 or completed.returncode!=0:raise RuntimeError('pinned data reconstruction failed')
 assert sha(data/'stream.u16')==EXPECTED_TAPE and (data/'stream.u16').stat().st_size==924588878
 assert sha(data/'manifest.json')==EXPECTED_MANIFEST
 (OUT/'manifest.json').write_bytes((data/'manifest.json').read_bytes())
 (OUT/'dev.npy').write_bytes((data/'dev.npy').read_bytes())
 # The regenerated final panel is neither scored nor copied into result output.
 return data

def gpu_preflight(study,checkpoint,env):
 # This engineering gate makes no optimizer updates and does not score a panel.
 script=study/'gpu_preflight.py'
 if not script.exists():raise RuntimeError('reviewed GPU preflight script missing from frozen payload')
 with (OUT/'gpu_preflight.log').open('w') as log:
  e=env.copy();e['CUDA_VISIBLE_DEVICES']='0'
  subprocess.run([sys.executable,'-u',str(script),'--checkpoint',str(checkpoint),
    '--out',str(OUT/'gpu_preflight.json'),'--pair-projection','factorized'],
    check=True,stdout=log,stderr=subprocess.STDOUT,env=e,timeout=setup_timeout(600))
 proof=json.loads((OUT/'gpu_preflight.json').read_text())
 if proof.get('passed') is not True:raise RuntimeError('GPU preflight did not pass')

def worker(gpu,arms,study,data,checkpoint,env):
 for until in range(STAGE_STEPS,TOTAL_STEPS+1,STAGE_STEPS):
  for arm in arms:
   remaining=SOFT_SECONDS-(time.monotonic()-START_MONOTONIC)
   if STOP.is_set() or remaining<=120:
    record_worker(f'gpu{gpu}',{'phase':'stopped_before_launch','arm':arm,'until':until});return
   e=env.copy();e['CUDA_VISIBLE_DEVICES']=str(gpu)
   command=[sys.executable,'-u',str(study/'train.py'),'--arm',arm,'--seed',str(SEED),
    '--data',str(data),'--checkpoint',str(checkpoint),'--out',str(OUT/'fits'),
    '--device','cuda','--total-steps',str(TOTAL_STEPS),'--until',str(until),
    '--max-seconds',str(remaining),'--checkpoint-grace','60','--threads','3',
    '--save-every','128','--eval-every','1024','--retain-every','1024','--pair-projection','factorized']
   with (OUT/f'{arm}.stage-{until:06d}.log').open('w') as log:
    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=e)
    with LOCK:
     PROCESSES[gpu]=process;STATUS['jobs_launched_by_this_kernel']+=1
    record_worker(f'gpu{gpu}',{'phase':'training','arm':arm,'until':until,'pid':process.pid})
    code=process.wait()
    with LOCK:PROCESSES.pop(gpu,None)
   receipt_path=OUT/'fits'/f'{arm}-{SEED}.receipt.json'
   receipt=json.loads(receipt_path.read_text()) if receipt_path.exists() else None
   record_worker(f'gpu{gpu}',{'phase':'stage_finished','arm':arm,'until':until,'exit_code':code,
     'actual_steps':None if receipt is None else receipt.get('steps')})
   if code!=0:STOP.set();raise RuntimeError(f'{arm} stage {until} failed with exit {code}')
   if receipt is None or receipt.get('steps',0)<until:return
 record_worker(f'gpu{gpu}',{'phase':'all_stages_complete'})

def final_evaluation(study,data,checkpoint,env):
 receipts=[]
 for arm in STATUS['arms']:
  path=OUT/'fits'/f'{arm}-{SEED}.receipt.json'
  receipts.append(json.loads(path.read_text()) if path.exists() else None)
 if not all(r is not None and r.get('training_complete') is True and r.get('steps')==TOTAL_STEPS and
            r.get('exposure')==TOTAL_STEPS*4096 for r in receipts):
  write_status(final_evaluation={'phase':'skipped','reason':'not_all_four_fixed_budget_fits_complete','final_panel_opened':False});return
 remaining=HARD_SECONDS-(time.monotonic()-START_MONOTONIC)-60
 if remaining<60:
  write_status(final_evaluation={'phase':'skipped','reason':'insufficient_remaining_deadline','final_panel_opened':False});return
 # The evaluator independently verifies checkpoint/identity/completeness gates
 # before opening the hash-qualified reserved panel. It never fits a model.
 write_status(phase='final_evaluation',final_evaluation={'phase':'running','maximum_seconds':remaining})
 e=env.copy();e['CUDA_VISIBLE_DEVICES']='0'
 with (OUT/'final_evaluation.log').open('w') as log:
  try:
   process=subprocess.run([sys.executable,'-u',str(study/'final_evaluate.py'),'--out',str(OUT/'fits'),
    '--data',str(data),'--checkpoint',str(checkpoint),'--seed',str(SEED),'--device','cuda'],
    stdout=log,stderr=subprocess.STDOUT,env=e,timeout=remaining)
  except subprocess.TimeoutExpired:
   write_status(final_evaluation={'phase':'timed_out','reason':'hard_deadline_reserve'});return
 if process.returncode!=0:
  write_status(final_evaluation={'phase':'failed','exit_code':process.returncode});return
 result=OUT/'fits'/'final_results.json'
 if not result.exists():raise RuntimeError('evaluator completed without its required result receipt')
 proof=json.loads(result.read_text())
 if proof.get('status')!='completed' or proof.get('steps_per_arm')!=TOTAL_STEPS or proof.get('additional_training_targets_per_arm')!=TOTAL_STEPS*4096:
  raise RuntimeError('evaluator result receipt has an unexpected completion or exposure identity')
 write_status(final_evaluation={'phase':'complete','result_path':str(result.relative_to(OUT)), 'result_sha256':sha(result)})

def finalize():
 receipts={}
 for arm in STATUS['arms']:
  path=OUT/'fits'/f'{arm}-{SEED}.receipt.json'
  receipts[arm]=json.loads(path.read_text()) if path.exists() else None
 complete=all(r is not None and r.get('training_complete') is True and r.get('steps')==TOTAL_STEPS for r in receipts.values())
 evaluated=STATUS.get('final_evaluation',{}).get('phase')=='complete'
 phase=('complete' if evaluated else 'fits_complete_evaluation_pending_or_failed') if complete else 'partial_or_failed'
 write_status(phase=phase,receipts=receipts,
  all_four_complete=complete,comparison_rule='Use only common retained exposure across arms; partial fits are not full-budget results.')
 # Loose files are primary output custody. This bounded index is cheap even if a
 # large checkpoint archive cannot finish before the provider deadline.
 hashes={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and not p.name.endswith('.tmp') and p.name!='OUTPUT_SHA256.json'}
 (OUT/'OUTPUT_SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n')

def main():
 write_status();safe_extract()
 env=os.environ.copy();env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='true',RAYON_NUM_THREADS='4')
 # Must precede torch import to make deterministic CUDA matrix operations valid.
 os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8')
 import torch
 names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
 write_status(torch=str(torch.__version__),cuda=torch.version.cuda,accelerators=names)
 if names!=['Tesla T4','Tesla T4']:raise RuntimeError(f'Expected two T4 accelerators, observed {names}')
 if str(torch.__version__)!='2.11.0+cu130':raise RuntimeError('Pinned CUDA runtime differs from historical source environment')
 checkpoint=checkpoint_from_mount();write_status(source_checkpoint_mount=str(checkpoint),source_checkpoint_sha256=EXPECTED_CHECKPOINT)
 study=ROOT/'cog040_memory_compare_003'
 write_status(phase='gpu_preflight');gpu_preflight(study,checkpoint,env)
 subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','-q','tokenizers==0.21.4'],check=True,timeout=setup_timeout(180))
 data=prepare_data(env);write_status(phase='training')
 pool=concurrent.futures.ThreadPoolExecutor(max_workers=2)
 futures=[pool.submit(worker,0,['original','pairs'],study,data,checkpoint,env),
          pool.submit(worker,1,['independent','wider'],study,data,checkpoint,env)]
 try:
  while not all(f.done() for f in futures):
   elapsed=time.monotonic()-START_MONOTONIC
   if elapsed>=SOFT_SECONDS or any(f.done() and f.exception() is not None for f in futures):STOP.set()
   if STOP.is_set():
    with LOCK:running=list(PROCESSES.values())
    for process in running:
     if process.poll() is None:process.terminate()
   if elapsed>=HARD_SECONDS:
    with LOCK:running=list(PROCESSES.values())
    for process in running:
     if process.poll() is None:process.kill()
   write_status();time.sleep(15)
  for future in futures:future.result()
 finally:pool.shutdown(wait=True)
 final_evaluation(study,data,checkpoint,env)

if __name__=='__main__':
 failed=False
 try:main()
 except BaseException as error:
  failed=True;write_status(error=repr(error));traceback.print_exc()
 finally:finalize()
 if failed:sys.exit(1)
