"""Kaggle port of the pinned matched CURVE-003 run. Files, not notebook cache, are checkpoint authority."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import os
import shutil
import sys
import torch
import train_curve003 as t

DATA = Path("/kaggle/input")
OUT = Path("/kaggle/working/curve003-kaggle")
SCRATCH = Path("/kaggle/temp/curve003-input")
EXPECTED_DRAW = "b913e51dde45fd1614dae4c678ce211a083549a4d18eb416333db5177ea0fac1"
PINS = {"cog-2400.pt":t.MODEL,"attention-2400.pt":t.ATT,"train.jsonl":t.DATA,"dev.jsonl":t.DEV}
if not torch.cuda.is_available():
    raise RuntimeError("No Kaggle GPU selected. No training started.")
if (OUT/"COMPLETE.json").exists():
    raise RuntimeError("Refusing to overwrite a completed comparison.")
SCRATCH.mkdir(parents=True,exist_ok=True)
OUT.mkdir(parents=True,exist_ok=True)

roots=list(DATA.rglob("cog-curve-inputs.zip")) + list(DATA.rglob("cog-2400.pt"))
if len(roots)!=1:
    raise RuntimeError(f"Expected one exact private input: found {len(roots)}")
root=roots[0]
for name, digest in PINS.items():
    dst=SCRATCH/name
    if root.suffix==".zip":
        with ZipFile(root) as archive, archive.open(name) as src, dst.open("wb") as f:
            shutil.copyfileobj(src,f,8*1024*1024)
    else:
        dst=root.parent/name
    if t.sha(dst)!=digest:
        raise ValueError(f"Incorrect input: {name}")
if root.suffix!=".zip":
    SCRATCH=root.parent

# The original runner expects a payload at capture/*.pickle. Here it is a plain
# file with a digest sidecar; reading never executes pickle.
def persist(src, directory, tag, read=False):
    directory=Path(directory)
    dest=directory/"capture"/"payload.pickle"
    stamp=directory/"digest.json"
    if not read:
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix(".tmp")
        shutil.copyfile(src,tmp)
        digest=t.sha(tmp)
        if t.sha(Path(src))!=digest:
            raise IOError("Checkpoint copy failed")
        tmp.replace(dest)
        t.put(stamp,{"tag":tag,"sha256":digest})
        return digest,dest.stat().st_size
    got=json.loads(stamp.read_text())
    payload=dest.read_bytes()
    if got!={"tag":tag,"sha256":hashlib.sha256(payload).hexdigest()}:
        raise ValueError("Saved milestone bytes do not match their digest")
    if ":receipt:" in tag:
        _,_,arm,step=tag.split(":")
        weight=OUT/"versioned"/"weights"/arm/step/"capture"/"payload.pickle"
        if (not weight.is_file() or
            t.sha(weight)!=json.loads(payload)["checkpoint_sha256"]):
            raise ValueError("Receipt exists without exact resumable weights")
    return got["sha256"],payload

rw=t.windows
def windows(pool):
    d,n=rw(pool)
    if t.h([[pool[i][0],j] for i,j in d])!=EXPECTED_DRAW:
        raise ValueError("Reproduced training draw does not match")
    return d,n

t.base.persist=persist
t.windows=windows
# Time ceiling is longer on Kaggle T4 than the original Blackwell run; identical
# updates/data/LRs. Hardware results remain separate.
t.CAP={"cog":6000,"attention":1600}
sys.argv=["train_curve003", "--wiki", str(SCRATCH/"train.jsonl"), "--dev", str(SCRATCH/"dev.jsonl"),
          "--parents",str(SCRATCH),"--out",str(OUT),"--cache",str(OUT/"versioned")]
t.main()
