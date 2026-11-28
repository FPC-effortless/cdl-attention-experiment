"""Write deterministic gzip copies of raw results and a SHA-256 manifest."""
from pathlib import Path
import gzip
import hashlib
import sys

root=Path(sys.argv[1]);manifest=[]
for source in [root/"frozen.json",*sorted((root/"results").glob("*.json"))]:
    path=source.relative_to(root)
    data=source.read_bytes()
    packed=gzip.compress(data,mtime=0)
    assert gzip.decompress(packed)==data
    dest=root/"raw"/(str(path)+".gz");dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(packed)
    manifest.append(hashlib.sha256(data).hexdigest()+"  "+str(path))
(root/"raw"/"SHA256SUMS").write_text("\n".join(manifest)+"\n")
