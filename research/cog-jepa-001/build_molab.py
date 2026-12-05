"""Build an importable private MoLab notebook with hashed public DWIE training text."""
import argparse,base64,gzip,hashlib,json
from pathlib import Path
cli=argparse.ArgumentParser();cli.add_argument('--slim',action='store_true');slim=cli.parse_args().slim
paths=['model.py','train_jepa.py','data/AUDIT.json']+([] if slim else ['data/LOCAL_DWIE.jsonl'])
rows=[(p,hashlib.sha256(Path(p).read_bytes()).hexdigest(),base64.b64encode(gzip.compress(Path(p).read_bytes(),mtime=0)).decode()) for p in paths]
s='''import marimo
__generated_with = "0.26.1"
app = marimo.App(width="medium")

@app.cell
def _():
    import marimo as mo
    import torch
    return mo, torch

@app.cell
def _(mo, torch):
    launch = mo.ui.run_button(label="Run nine matched COG-JEPA CUDA fits")
    mo.vstack([mo.md("### COG-JEPA-001 | paired full training"), mo.md("Device: " + (torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU (cannot train)")), launch])
    return (launch,)

@app.cell
def _(mo, launch, torch):
    mo.stop(not launch.value, mo.md("Waiting for the CUDA launch. No model trained."))
    mo.stop(not torch.cuda.is_available(), mo.md("CUDA required. No optimizer steps ran."))
    import pathlib
    import base64
    import gzip
    import hashlib
    import subprocess
    import sys
    import shutil
    root = pathlib.Path("cog_jepa_001_job").absolute()
    root.mkdir(exist_ok=True, parents=True)
    payload = PAYLOAD
    for name, digest, encoded in payload:
        item = root / name
        item.parent.mkdir(exist_ok=True, parents=True)
        data = gzip.decompress(base64.b64decode(encoded))
        assert hashlib.sha256(data).hexdigest() == digest
        item.write_bytes(data)
    out = root / "results"
    out.mkdir(exist_ok=True)
    lock = root / "STARTED"
    mo.stop(lock.exists(), mo.md("Launch already recorded. Check the results folder or output instead of duplicating the run."))
    lock.touch()
    with subprocess.Popen([sys.executable, "-u", "train_jepa.py", "data/LOCAL_DWIE.jsonl", "data/AUDIT.json", "--out", "results"], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
        code = proc.wait()
    packed = pathlib.Path(shutil.make_archive(str(root / "COG-JEPA-001-fits"), "zip", out))
    mo.vstack([mo.md(f"Training subprocess exited {code}. Inspect FITS.json for the number actually completed."),mo.download(data=packed.read_bytes(),filename=packed.name,label="Download fit receipts and core checkpoints")])
    return

if __name__ == "__main__":
    app.run()
'''
if slim:
    dz=Path('data/LOCAL_DWIE.jsonl.gz'); dz.write_bytes(gzip.compress(Path('data/LOCAL_DWIE.jsonl').read_bytes(),mtime=0))
    s=s.replace('    launch = mo.ui.run_button','    datafile = mo.ui.file(label="Upload the audited DWIE gzip",filetypes=[".gz"])\n    launch = mo.ui.run_button')
    s=s.replace(')), launch])',')), datafile, launch])')
    s=s.replace('    return (launch,)','    return (launch,datafile)')
    s=s.replace('def _(mo, launch, torch):','def _(mo, launch, torch, datafile):')
    s=s.replace('    import pathlib','    mo.stop(not datafile.value,mo.md("Upload the audited DWIE gzip first."))\n    import pathlib')
    s=s.replace('    out = root / "results"','    (root / "data/LOCAL_DWIE.jsonl").write_bytes(gzip.decompress(datafile.value[0].contents))\n    out = root / "results"')
out=Path('cog_jepa_001_molab.py' if not slim else 'cog_jepa_001_slim_molab.py');out.write_text(s.replace('PAYLOAD',repr(rows)))
print(out.stat().st_size)
