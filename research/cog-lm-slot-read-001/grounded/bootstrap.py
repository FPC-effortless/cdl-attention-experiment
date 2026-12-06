"""Recover the two pinned parents through exact replay if browser transfer is unavailable."""
import argparse, hashlib, json, shutil, subprocess, sys, urllib.request
from pathlib import Path
import torch

TRI='4220b57e751ea1d50d2a9e2bec2eedf76fd980b7'
BASE='https://raw.githubusercontent.com/FPC-effortless/cdl-attention-experiment/'
PREFIX='research/cog-lm-context-002-paired/'
FILES={'pack.py':'e712a59677d905e7983be2ab8117617292eaabb316df60b324a79d7f5d88d08e',
       'train.py':'cf50f7f03adc3b9392eb0b0f54128689601ef22a62fbd6049fc94fdde6748581',
       'tri_parent.py':'954590745aae2ed3f0305af002850b24b2f384256aa9c0d1ec09b4b2f686ce24',
       'WIKITEXT_MANIFEST.json':'805c55dd790cd5a64a497f740a2e9b95b2b77f117e2865f5dce613d863d1de1d'}
FINGERPRINTS={'cog':'2a1feeb7f6b61db87972790e7dac96dd273ec16225bffb3a824f2f0a8383941f',
              'attention':'9d6e2faede9536ede9dd89569877392ffd43264e5bd0b721ec78eb923ad8dc36'}
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(url,p,h):
 if p.exists() and sha(p)==h:return
 t=p.with_suffix('.pending')
 with urllib.request.urlopen(url,timeout=75) as r,t.open('wb') as f:shutil.copyfileobj(r,f)
 if sha(t)!=h:raise ValueError(f'Unexpected source digest: {p.name}')
 t.replace(p)
def fingerprint(o):
 h=hashlib.sha256()
 for k,x in sorted(o['model'].items()):
    x=x.detach().cpu().contiguous()
    h.update(k.encode()+b'\0'+str(x.dtype).encode()+b'\0'+str(tuple(x.shape)).encode()+b'\0')
    h.update(x.numpy().tobytes())
 return h.hexdigest()
def rebuild(root):
 src=root/'src'
 src.mkdir(parents=True,exist_ok=True)
 for nm,h in FILES.items():get(BASE+TRI+'/'+PREFIX+nm,src/nm,h)
 manifest=json.loads((src/'WIKITEXT_MANIFEST.json').read_text())
 parq=root/'parquet';parq.mkdir(exist_ok=True)
 for nm,v in manifest['input_files'].items():get(v['url'],parq/nm,v['sha256'])
 packed=root/'packed'
 if not packed.exists():subprocess.run([sys.executable,'-u',str(src/'pack.py'),str(parq),str(packed)],check=True)
 for k in ('train','dev'):assert sha(packed/(k+'.jsonl'))==manifest[k]['sha256']
 sys.path.insert(0,str(src));import train as t
 for n,arm in [('cog','native'),('attention','attention')]:
    p=root/n/'weights.pt'
    if not p.exists():
      if arm=='attention':t.model_for=lambda seed,_:t.tri.build('17m','A'*12,seed)
      t.main(argparse.Namespace(train=packed/'train.jsonl',dev=packed/'dev.jsonl',manifest=src/'WIKITEXT_MANIFEST.json',out=root/n,arm=arm,seed=9301))
    o=torch.load(p,map_location='cpu',weights_only=True)
    key=fingerprint(o)
    print('PARENT_REPLAY',n,sha(p),key,flush=True)
    if key!=FINGERPRINTS[n]:raise ValueError('Replayed weights differ; do not substitute')
    shutil.copyfile(p,root/(n+'-1200.pt'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);rebuild(p.parse_args().root.resolve())
