"""Validate the eight archive receipts and their primary SHA256SUMS; no model loading."""
import hashlib, json, pathlib, zipfile, sys
base=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '.')
manifest=json.loads(pathlib.Path(__file__).with_name('ARCHIVES.json').read_text())
for a in manifest['archives']:
    p=base/a['archive']; assert p.stat().st_size==a['bytes']; assert hashlib.sha256(p.read_bytes()).hexdigest()==a['sha256'],p
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
        names=set(z.namelist()); n=0
        for line in z.read(a['manifest']).decode().splitlines():
            digest,f=line.strip().split(maxsplit=1); f=f.lstrip('*')
            path=next(x for x in (f,str(pathlib.PurePosixPath(a['manifest']).parent/f)) if x in names)
            assert hashlib.sha256(z.read(path)).hexdigest()==digest,(p,path);n+=1
        assert n==a['verified_entries']; print(p.name,n,'PASS')
