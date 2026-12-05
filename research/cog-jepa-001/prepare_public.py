"""Pinned public-source staging; compute is only in the separately invoked trainer."""
import importlib.util, os, pathlib, subprocess, sys
root=pathlib.Path.cwd()
deps=root/'public_deps'
requirements=[x for x in ('pyarrow==22.0.0','tokenizers==0.23.3') if importlib.util.find_spec(x.split('==')[0]) is None]
env=dict(os.environ)
if requirements:
    deps.mkdir(exist_ok=True)
    # This installs Python packages only, not a new torch or GPU runtime.
    subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','--target',str(deps),*requirements],check=True)
if deps.is_dir():
    env['PYTHONPATH']=str(deps)+os.pathsep+env.get('PYTHONPATH','')
subprocess.run([sys.executable,'-u','rebuild.py','--audit','TRAIN_MANIFEST.json'],env=env,check=True)
print('READY_FROM_PINNED_PUBLIC_INPUT',flush=True)
