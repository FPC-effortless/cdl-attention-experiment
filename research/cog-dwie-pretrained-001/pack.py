import hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
def main():
    files=sorted({Path(x) for x in ['pretrained.py','compare.py','diagnose.py','profile_pretrained.py','report.py','pack.py',
            'REPLAY.md','REPORT.md','NEXT.md','MODEL_SHA256SUMS','RESULTS.json','COMPARISON.json','DIAGNOSTIC.json','run.log','comparison.log']}
            | {p for pat in ('PROFILE-*.json','profile-*.log','head-*.pt','test-*.json') for p in Path('.').glob(pat)})
    sums=''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n' for f in files)
    dest=Path('../COG_DWIE_PRETRAINED_001_HANDOFF.zip')
    with ZipFile(dest,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for f in files:z.write(f,f.name)
        z.writestr('SHA256SUMS',sums)
    with ZipFile(dest) as z:
        assert z.testzip() is None
        for line in sums.splitlines():
            h,n=line.split('  ',1);assert hashlib.sha256(z.read(n)).hexdigest()==h
    print(dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest(),len(files))
if __name__=='__main__': main()
