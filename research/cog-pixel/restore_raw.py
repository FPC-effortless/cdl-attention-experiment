"""Restore raw evidence alongside the committed source; never silently replace files."""
from pathlib import Path, PurePosixPath
import hashlib, zipfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'evidence' / 'COG_PIXEL_RAW_OUTPUTS_002_003.zip'
EXPECTED = '41b81d2cd2ae743e7cac58dcea3672926bfbed01cb8cc98f9995055b5f78fe29'

def digest(data):
    return hashlib.sha256(data).hexdigest()

assert digest(ARCHIVE.read_bytes()) == EXPECTED, 'raw archive digest mismatch'
with zipfile.ZipFile(ARCHIVE) as z:
    assert z.testzip() is None
    names = z.namelist()
    assert len(names) == len(set(names)) == 92
    for info in z.infolist():
        name = PurePosixPath(info.filename)
        if name.is_absolute() or '..' in name.parts or name.parts[0] not in ('pixel002', 'pixel003'):
            raise ValueError('unsafe path: ' + str(name))
        if info.is_dir():
            continue
        p = ROOT.joinpath(*name.parts)
        if not p.resolve().is_relative_to(ROOT):
            raise ValueError('path escapes evidence root: ' + str(p))
        b = z.read(info)
        if p.exists() and p.read_bytes() != b:
            raise ValueError('refusing overwrite: ' + str(p))
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_bytes(b)
for stage in ('002', '003'):
    root = ROOT / ('pixel' + stage)
    manifest = root / ('PIXEL' + stage + '_SHA256SUMS')
    ok = 0
    pending = []
    for line in manifest.read_text().splitlines():
        sha, name = line.split('  ', 1)
        path = PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('unsafe manifest path')
        p = root.joinpath(*path.parts)
        if not p.resolve().is_relative_to(root):
            raise ValueError('manifest path escapes root')
        if not p.is_file() and p.name == 'model.pt':
            pending.append(name)
            continue
        assert p.is_file() and digest(p.read_bytes()) == sha, name
        ok += 1
    print('PIXEL-' + stage, 'verified entries:', ok, 'missing original model.pt:', len(pending))
    for name in pending:
        print('CHECKPOINT CUSTODY PENDING:', name)
