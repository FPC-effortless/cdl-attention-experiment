from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
names=['REPORT.md','codec.cc','trial.py','RESULTS.json','PER_DOCUMENT.json','run.log','pack.py']
dst=Path('../NEXUS_INFO_002_EQUAL_MEMORY_HANDOFF.zip')
s=''.join(f'{hashlib.sha256(Path(n).read_bytes()).hexdigest()}  {n}\n' for n in names)
with ZipFile(dst,'w',ZIP_DEFLATED,compresslevel=6) as z:
    for n in names:z.write(n)
    z.writestr('SHA256SUMS',s)
with ZipFile(dst) as z:
    assert z.testzip() is None
    for l in s.splitlines():
        h,n=l.split('  ',1);assert hashlib.sha256(z.read(n)).hexdigest()==h
print(dst.stat().st_size,hashlib.sha256(dst.read_bytes()).hexdigest())
