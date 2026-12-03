"""Hash the complete local009 engineering record, without touching prior studies."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
paths = sorted(p for p in HERE.rglob('*') if p.is_file()
               and '__pycache__' not in p.parts
               and p.name != 'ARTIFACT_SHA256.json'
               and p.suffix not in ('.zip', '.pyc'))
manifest = {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
(HERE/'ARTIFACT_SHA256.json').write_text(json.dumps(manifest, indent=2)+'\n')
print(json.dumps(dict(files=len(paths), bytes=sum(p.stat().st_size for p in paths),
                     manifest_sha256=hashlib.sha256((HERE/'ARTIFACT_SHA256.json').read_bytes()).hexdigest())))
