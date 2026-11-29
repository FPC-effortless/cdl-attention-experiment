"""Bundle the experiment, episode flags, selected weights, and a SHA-256 manifest."""
import hashlib,json,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
tag=json.loads((root/'all-choice.json').read_text())['best']
paths=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix in ('.py','.json','.md'))
for seed in (9731,9743,9769):
    paths.append(root/tag/f'{seed}-111-256.pt' if tag.isalpha() else root/f'{seed}-{tag}-256.pt')
archive=Path('/mnt/data/COG_029_angular_gate.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    hashes={}
    for path in paths:
        name=str(path.relative_to(root));data=path.read_bytes()
        hashes[name]=hashlib.sha256(data).hexdigest();z.writestr(name,data)
    z.writestr('SHA256.json',json.dumps(hashes,indent=2))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in hashes.items())
print(archive,len(paths),archive.stat().st_size)
