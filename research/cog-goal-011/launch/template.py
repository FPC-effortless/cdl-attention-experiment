"""Private COG-011 job. The provider hard cap is specified by submit_once.py."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

ARCHIVE_B64 = "__ARCHIVE__"
ARCHIVE_SHA = "__SHA256__"
OUTPUT = Path("/kaggle/working/cog-goal-011")
START = time.monotonic()


def store(name, value):
    path=OUTPUT/name
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n")
    tmp.replace(path)


def extract(data, folder):
    if hashlib.sha256(data).hexdigest()!=ARCHIVE_SHA:
        raise RuntimeError("Source package identity mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as package:
        members=package.namelist()
        if len(members)!=len(set(members)) or any(Path(p).is_absolute() or ".." in Path(p).parts for p in members):
            raise ValueError("Unexpected archive entry")
        package.extractall(folder)
    return {p:hashlib.sha256((folder/p).read_bytes()).hexdigest() for p in members}


def main():
    OUTPUT.mkdir(parents=True,exist_ok=False)
    status={"phase":"setup","source_sha256":ARCHIVE_SHA,"complete":False}
    store("status.json",status)
    try:
        raw=base64.b64decode(ARCHIVE_B64,validate=True)
        with tempfile.TemporaryDirectory(dir="/kaggle/temp") as folder:
            source=Path(folder)
            sources=extract(raw,source)
            (OUTPUT/"executed_source.zip").write_bytes(raw)
            store("source_hashes.json",sources)
            status["phase"]="experiment"
            store("status.json",status)
            env={**os.environ,"CUBLAS_WORKSPACE_CONFIG":":4096:8","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
            with (OUTPUT/"training.log").open("w") as log:
                completed=subprocess.run([sys.executable,"-u",str(source/"cog_goal_011/study.py"),
                         str(OUTPUT),"/kaggle/input",str(START+2400)],stdin=subprocess.DEVNULL,
                         stdout=log,stderr=subprocess.STDOUT,env=env,cwd=source,timeout=max(1,START+2490-time.monotonic()))
            status["worker_returncode"]=completed.returncode
            if completed.returncode!=0 or not (OUTPUT/"comparison.json").is_file():
                raise RuntimeError("Scientific comparison incomplete; inspect training.log")
            status.update(phase="complete",complete=True)
    except Exception as error:
        status.update(phase="incomplete",error=type(error).__name__,message=str(error))
    finally:
        status["driver_seconds"]=time.monotonic()-START
        store("status.json",status)
        files=sorted(p for p in OUTPUT.rglob("*") if p.is_file() and p.name!="output_sha256.json")
        store("output_sha256.json",{str(p.relative_to(OUTPUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        print(json.dumps(status),flush=True)
    # Preserve all available diagnostics under Kaggle's normal output finalization.
    # The study is qualified solely by its explicit complete status and cell records.


if __name__=="__main__":
    main()
