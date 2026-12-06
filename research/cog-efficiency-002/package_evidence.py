"""Create a self-verifying source/results package without checkpoint duplication."""
import hashlib
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
primary = HERE / 'results/primary'
done = json.loads((primary / 'completion.json').read_text())
if not done['complete'] or not done['parent_files_unchanged']:
    raise SystemExit('Refusing to package an unqualified primary campaign')

def sha(data):
    return hashlib.sha256(data).hexdigest()

parents = json.loads((HERE / 'preserved_parent_files.json').read_text())
for relative, expected in parents['sha256'].items():
    if sha((ROOT / relative).read_bytes()) != expected:
        raise SystemExit('Parent source/evidence changed: ' + relative)
paths = {ROOT / relative for relative in parents['sha256']}
paths |= {ROOT / 'AGENTS.md', ROOT / '.agents/skills/fpc-universal/SKILL.md',
          ROOT / '.github/workflows/cog-efficiency-002.yml'}
archive = HERE / 'COG_EFFICIENCY_002_EVIDENCE.zip'
for path in HERE.rglob('*'):
    if path.is_file() and '__pycache__' not in path.parts and path not in [archive, HERE / 'EVIDENCE.json']:
        paths.add(path)
entries = {}
for path in sorted(paths):
    blob = path.read_bytes()
    entries[path.relative_to(ROOT).as_posix()] = {'bytes': len(blob), 'sha256': sha(blob)}
manifest = {'study': 'COG-EFFICIENCY-002', 'parent_commit': parents['commit'],
            'files': entries, 'checkpoint_weights_included': False,
            'checkpoint_dependency': 'GitHub Actions run 46564856445; IDs/digests in results/artifact_metadata.json',
            'original_evidence_preserved': True}
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for relative in entries:
        info = zipfile.ZipInfo(relative, date_time=(2026, 12, 6, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, (ROOT / relative).read_bytes())
    info = zipfile.ZipInfo('MANIFEST.json', date_time=(2026, 12, 6, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    z.writestr(info, json.dumps(manifest, indent=2)+'\n')
with zipfile.ZipFile(archive) as z:
    for relative, expected in entries.items():
        assert sha(z.read(relative)) == expected['sha256'], relative
receipt = {'study': 'COG-EFFICIENCY-002', 'archive': archive.name,
           'archive_bytes': archive.stat().st_size, 'archive_sha256': sha(archive.read_bytes()),
           'manifest_files': len(entries), 'verified_entries': len(entries),
           'parent_commit': parents['commit'], 'timing_sha256': done['timing_sha256'],
           'timing_rows': done['timing_rows'], 'decode_calls': done['measured_decode_calls'],
           'original_files_preserved': len(parents['sha256']),
           'checkpoint_weights_included': False,
           'gpu_tested': False, 'energy_measured': False}
(HERE / 'EVIDENCE.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt, indent=2))
