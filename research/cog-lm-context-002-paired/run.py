"""Start matched native and context jobs from immutable public input files."""
import hashlib,json,os,subprocess,sys,urllib.request
from pathlib import Path

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    code=Path(__file__).resolve().parent
    root=Path(sys.argv[1]).resolve()
    root.mkdir(parents=True,exist_ok=True)
    public=root/'public';public.mkdir(exist_ok=True)
    manifest=code/'WIKITEXT_MANIFEST.json'
    m=json.loads(manifest.read_text())
    for name,r in m['input_files'].items():
        dest=public/name
        if not dest.exists():
            print('FETCH',name,flush=True)
            tmp=dest.with_suffix('.part')
            with urllib.request.urlopen(r['url'],timeout=120) as resp,tmp.open('wb') as out:
                while x:=resp.read(2**20):out.write(x)
            if sha(tmp)!=r['sha256']:raise RuntimeError(f'Bad source bytes: {name}')
            tmp.replace(dest)
        if sha(dest)!=r['sha256']:raise RuntimeError(f'Bad source cache: {name}')
    data=root/'packed'
    if not data.exists():subprocess.run([sys.executable,str(code/'pack.py'),str(public),str(data)],check=True)
    for k in ('train','dev'):
        if sha(data/(k+'.jsonl'))!=m[k]['sha256']:raise RuntimeError(f'Unpinned {k} split')
    print('CORPUS_VERIFIED',m['train']['saved_articles'],m['dev']['saved_articles'],flush=True)
    for arm in ('native','context'):
        dest=root/arm
        if (dest/'COMPLETE.json').exists():continue
        subprocess.run([sys.executable,'-u',str(code/'train.py'),str(data/'train.jsonl'),str(data/'dev.jsonl'),str(manifest),str(dest),'--arm',arm],check=True)
    n,c=[json.loads((root/a/'COMPLETE.json').read_text()) for a in ('native','context')]
    assert all(n[k]==c[k] for k in ('params','initial_sha256','draw_sha256','train_sha256','dev_sha256','nominal_targets','seed'))
    assert [r['id'] for r in n['development']]==[r['id'] for r in c['development']]
    print('PAIRED_COMPLETE',flush=True)
if __name__=='__main__':main()
