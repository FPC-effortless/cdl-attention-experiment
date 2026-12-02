"""Private, GPU-only mathematical operator experiment; no model fitting."""
import base64,gzip,hashlib,json,os,subprocess,sys,time,traceback,zipfile
from pathlib import Path

PAYLOAD='__PAYLOAD__'
DIGEST='__DIGEST__'
ROOT=Path('/kaggle/temp/cog-pair-free-007-source')
OUT=Path('/kaggle/working/cog-pair-free-007')
OUT.mkdir(parents=True,exist_ok=True)
started=time.monotonic()
status=dict(study='COG-Pair-Free-007',phase='setup',provider_timeout_seconds=900,
            benchmark_soft_seconds=600,scientific_model_fits=0,source_payload_sha256=DIGEST)
def save(**updates):
    status.update(updates);status['wall_seconds']=time.monotonic()-started
    (OUT/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    print(json.dumps(status),flush=True)
try:
    compressed=base64.b64decode(PAYLOAD)
    assert hashlib.sha256(compressed).hexdigest()==DIGEST
    payload=json.loads(gzip.decompress(compressed))
    hashes={}
    with zipfile.ZipFile(OUT/'executed_source.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name,contents in payload.items():
            rel=Path(name)
            assert not rel.is_absolute() and '..' not in rel.parts
            path=ROOT/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(contents)
            hashes[name]=hashlib.sha256(contents.encode()).hexdigest();archive.write(path,name)
    (OUT/'SOURCE_SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    import torch
    assert torch.cuda.is_available(),'No CPU fallback for this experiment'
    assert 'T4' in torch.cuda.get_device_name(0),'Unexpected accelerator'
    save(phase='gpu_measurement',torch_version=torch.__version__,gpu=torch.cuda.get_device_name(0))
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='0';env['OMP_NUM_THREADS']='2';env['MKL_NUM_THREADS']='2'
    env['COG007_REFERENCE']=str(ROOT/'native/model.py')
    subprocess.run([sys.executable,'-u',str(ROOT/'cog_pair_free_007/gpu_measure.py'),
        '--output',str(OUT/'measurements'),'--device','cuda:0','--max-seconds','600'],
        env=env,check=True,timeout=720)
    save(phase='measurement_process_returned')
except BaseException as error:
    save(phase='error',error_type=type(error).__name__,error=str(error));traceback.print_exc();raise
finally:
    hashes={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in OUT.rglob('*') if p.is_file() and p.name!='OUTPUT_SHA256.json'}
    (OUT/'OUTPUT_SHA256.json').write_text(json.dumps(hashes,indent=2)+'\n')
