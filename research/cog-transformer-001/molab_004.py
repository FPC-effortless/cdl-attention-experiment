# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo", "torch", "pyarrow", "huggingface-hub"]
# ///
import marimo

app = marimo.App()

@app.cell
def _():
    import marimo as mo
    import os as _launch_os
    import subprocess as sp
    import sys
    from pathlib import Path
    import torch
    import pyarrow
    import huggingface_hub

    repo = Path("/tmp/cog-transformer-004-source")
    data = Path("/tmp/cog-transformer-004-wikitext")
    out = Path.cwd() / "cog-transformer-004-fp32"
    pin = "1a49331d5576fcb7a2a5b921b7100c2c658ce20f"
    remote = "https://github.com/FPC-effortless/cdl-attention-experiment.git"
    src = repo / "research/cog-transformer-001"
    _launch_os.environ["PYTHONPATH"] = str(src)
    modes = ["gqa", "gqa_frontend", "native", "hybrid_full", "hybrid_local", "hybrid_fifo", "hybrid_assisted"]
    preflight = mo.ui.run_button(label="Run Blackwell admission for all seven arms")
    mo.vstack([mo.md("## COG Transformer 004: all seven arms, seeds 17/29/43"), preflight])
    return data, modes, mo, out, pin, preflight, remote, repo, sp, src, sys, torch

@app.cell
def _(data, modes, mo, out, pin, preflight, remote, repo, sp, src, sys, torch):
    mo.stop(not preflight.value)
    if not torch.cuda.is_available():
        raise RuntimeError("Select an actual CUDA runtime in Notebook Specs; no CPU fallback.")
    print("GPU:", torch.cuda.get_device_name(), "PyTorch:", torch.__version__, flush=True)
    if not repo.exists():
        repo.mkdir()
        sp.run(["git","init","-q",str(repo)], check=True)
    sp.run(["git","-C",str(repo),"fetch","--depth=1",remote,pin], check=True)
    sp.run(["git","-C",str(repo),"checkout","--detach","FETCH_HEAD"], check=True)
    assert sp.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()==pin
    sp.run([sys.executable,str(src/"prepare_wikitext.py"),"--out",str(data),"--splits","train","validation"],check=True)
    out.mkdir(exist_ok=True)
    receipt = out / "blackwell-preflight.json"
    proc=sp.run([sys.executable,str(src/"qualify_real.py"),"--device","cuda","--precision","fp32","--context","4096","--train",str(data/"train.jsonl"),"--valid",str(data/"validation.jsonl"),"--out",str(receipt),"--modes",*modes])
    mo.vstack([mo.md("Admission exit code: **" + str(proc.returncode) + "**"), mo.download(receipt.read_bytes(),filename=receipt.name) if receipt.exists() else mo.md("No receipt was emitted.")])
    return (proc,)

@app.cell
def _(data, mo, out, proc, sp, src, sys):
    mo.stop(proc.returncode != 0, mo.md("Do not launch: at least one arm failed admission."))
    launch = mo.ui.run_button(label="Start full 21-fit campaign after durable checkpoint storage is attached")
    mo.vstack([mo.md("FP32 · 100M bytes/fit · 4,096 context · all seven arms × three seeds. Before launch, set COG004_DURABLE_DIR to a verified mounted private research folder. Local notebook scratch is not acceptable."), launch])
    return (launch,)

@app.cell
def _(data, launch, mo, sp, src, sys):
    import os
    from pathlib import Path as P
    import tempfile
    mo.stop(not launch.value)
    target = os.environ.get("COG004_DURABLE_DIR")
    if not target or not P(target).is_absolute() or not P(target).is_dir():
        raise RuntimeError("Verified durable checkpoint directory required.")
    with tempfile.NamedTemporaryFile(dir=target) as marker:
        marker.write(b"readback OK")
        marker.flush()
        os.fsync(marker.fileno())
        assert P(marker.name).read_bytes() == b"readback OK"
    sp.run([sys.executable,str(src/"campaign.py"),"--data",str(data),"--out",str(P(target)/"cog-transformer-004-fp32"),"--precision","fp32","--seeds","17","29","43","--target-bytes","100000000","--context","4096","--batch","2"],check=True)
    return

if __name__ == "__main__":
    app.run()
