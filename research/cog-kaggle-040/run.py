import os,sys,zipfile,pathlib,hashlib,json,subprocess,time
root=pathlib.Path('/kaggle/working/cog040')
root.mkdir(exist_ok=True)
archives=list(pathlib.Path('/kaggle/input').rglob('cog040-input.zip'))
if archives:
    with zipfile.ZipFile(archives[0]) as z:
        assert z.testzip() is None
        assert all(not pathlib.PurePosixPath(n).is_absolute() and '..' not in pathlib.PurePosixPath(n).parts for n in z.namelist())
        z.extractall(root)
else:
    root=next(pathlib.Path('/kaggle/input').rglob('manifest.json')).parent
manifest=json.loads((root/'manifest.json').read_text())
for name,digest in manifest.items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
os.environ['COG_INPUT']=str(root)
os.environ['COG_OUTPUT']='/kaggle/working/results'
os.environ['PYTHONPATH']=str(root)
import torch
assert torch.cuda.is_available(),'GPU allocation required'
devices=torch.cuda.device_count()
print('verified input files',len(manifest),'GPUs',[torch.cuda.get_device_name(i) for i in range(devices)],flush=True)
jobs=[(arm,seed) for seed in (9503,9517,9533) for arm in ('HH','GQA')]
active={}
while jobs or active:
    for i in range(min(2,devices)):
        if i not in active and jobs:
            arm,seed=jobs.pop(0)
            proc=subprocess.Popen([sys.executable,str(root/'train.py'),arm,str(seed),f'cuda:{i}'],cwd=root)
            active[i]=(proc,arm,seed)
    for i,(proc,arm,seed) in list(active.items()):
        status=proc.poll()
        if status is not None:
            assert status==0,(arm,seed,status)
            print('completed',arm,seed,flush=True)
            del active[i]
    time.sleep(5)
print('All six 18-pass models and evaluations complete',flush=True)
