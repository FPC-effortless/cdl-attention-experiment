"""Fetch pinned upstream code and the original, authenticated GitHub run artifacts."""
import hashlib,json,os,subprocess,zipfile
from pathlib import Path
root=Path(os.environ.get('COG_SCALE_DIR','/tmp/cog037'));root.mkdir(exist_ok=True,parents=True)
repo='FPC-effortless/cdl-attention-experiment'
rev='4ca86ed7ffaedafafa43fa24eb285d6a7173a4e0'
for directory,id_ in [('audit',15313879062),('ck',15311212234),('h9503',15310744694),('h9533',15310699760),('g9503',15311226112),('g9517',15310947347),('g9533',15311018027)]:
    path=root/(directory+'.zip')
    if not path.exists():
        with path.open('wb') as f:subprocess.run(['gh','api',f'repos/{repo}/actions/artifacts/{id_}/zip'],stdout=f,check=True)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        for name in z.namelist():
            if name!=Path(name).name:raise ValueError('Unexpected archive path')
        z.extractall(root/directory)
for k,v in json.loads((root/'ck/result.json').read_text())['source'].items():
    path=root/k
    if not path.exists():path.write_bytes(subprocess.check_output(['git','show',rev+':research/retrieval-scale-002a/'+k]))
    assert hashlib.sha256(path.read_bytes()).hexdigest()==v
for directory in ['ck','h9503','h9533','g9503','g9517','g9533']:
    d=root/directory;r=json.loads((d/'result.json').read_text())
    assert hashlib.sha256((d/'checkpoint.pt').read_bytes()).hexdigest()==r['checkpoint_sha256']
for r in json.loads((root/'audit/comparison.json').read_text())['results']:
    assert hashlib.sha256((root/'audit'/r['raw']).read_bytes()).hexdigest()==r['raw_sha256']
