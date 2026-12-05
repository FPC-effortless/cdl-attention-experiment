from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
p=Path('../COG_NEXUS_DISTILL_001_HANDOFF.zip')
files=sorted({Path(n) for n in ('distill.py','verify_proposals.py','summarize.py','time_student.py','report.py','make_archive.py','PROTOCOL.md','NEXUS_V2.md','REPLAY.md',
                  'REPORT.md','NEXT.md','FITS.json','RESULTS.json','PROFILE.json','PROPOSAL_CHECK.json','run.log','validate.log')}
                   | {f for pat in ('*.pt','*.predictions.json') for f in Path('.').glob(pat)})
checks=''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n' for f in files)
with ZipFile(p,'w',ZIP_DEFLATED,compresslevel=6) as z:
    for f in files:z.write(f,f.name)
    z.writestr('SHA256SUMS',checks)
with ZipFile(p) as z:
    assert not z.testzip()
    for line in checks.splitlines():
        h,n=line.split('  ',1); assert hashlib.sha256(z.read(n)).hexdigest()==h
print(p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest(),len(files))
