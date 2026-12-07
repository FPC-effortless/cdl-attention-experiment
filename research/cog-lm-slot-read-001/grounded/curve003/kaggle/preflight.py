"""Kaggle checkpoint custody preflight. This does not train or modify weights."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import shutil
import torch

pins = {
    "cog-2400.pt": "758d943e6d680c5e40eba424c1308a6869c216c840d20a47c6e096d8e346e839",
    "attention-2400.pt": "a7a0a3245698a1d79849c20087f3028c3bcbf59d712135b7a466249936e7fd49",
    "train.jsonl": "3347bf23ce03e788044f237434fc41af369734532c64a8cc9186a2d62681c273",
    "dev.jsonl": "002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca",
}
root = Path("/kaggle/input")
output = Path("/kaggle/working")
candidates = list(root.rglob("cog-curve-inputs.zip")) + list(root.rglob("cog-2400.pt"))
if len(candidates) != 1:
    raise RuntimeError(f"Attach exactly one pinned COG input dataset; found {len(candidates)}")
source = candidates[0]
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
checks = {}
for filename, expected in pins.items():
    digest = hashlib.sha256()
    if source.suffix == ".zip":
        archive = ZipFile(source)
        stream = archive.open(filename)
    else:
        archive = None
        stream = (source.parent / filename).open("rb")
    dest = (output / "cog-custody-probe.pt") if filename == "cog-2400.pt" else None
    with stream:
        for_copy = dest.open("wb") if dest else None
        try:
            while chunk := stream.read(8 * 1024 * 1024):
                digest.update(chunk)
                if for_copy is not None:
                    for_copy.write(chunk)
        finally:
            if for_copy is not None:
                for_copy.close()
    if archive is not None:
        archive.close()
    if digest.hexdigest() != expected:
        raise ValueError(f"Input hash mismatch: {filename}")
    checks[filename] = expected
probe = output / "cog-custody-probe.pt"
if sha(probe) != pins["cog-2400.pt"]:
    raise ValueError("Checkpoint output copy did not verify")
payload = torch.load(probe, weights_only=True, map_location="cpu")
steps = {int(v["step"]) for v in payload["optimizer"]["state"].values()}
if payload["arm"] != "cog" or payload["step"] != 2400 or steps != {4200}:
    raise ValueError("Pinned checkpoint did not restore expected optimizer lineage")
device = torch.cuda.get_device_name() if torch.cuda.is_available() else None
result = dict(inputs=checks, output_bytes=probe.stat().st_size,
              output_sha256=sha(probe), optimizer_step=4200, cuda_device=device,
              torch_version=str(torch.__version__), training_updates=0,
              still_required="Download the completed Kaggle output and verify its SHA-256 independently.")
(output / "custody.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
