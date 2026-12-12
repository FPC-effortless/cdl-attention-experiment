"""Checkpoint-first training entry point. Requires private HF storage before compute."""
import argparse, json, os, subprocess, sys
from pathlib import Path
from huggingface_hub import HfApi
from preserve_checkpoint import package,private_upload,sha
from model import MODES

def main():
    p=argparse.ArgumentParser();p.add_argument("--train",required=True);p.add_argument("--valid",required=True)
    p.add_argument("--out",required=True);p.add_argument("--mode",choices=MODES,required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--target-bytes",type=int,default=8_000_000);p.add_argument("--device",choices=["cpu","cuda"],default="cuda");p.add_argument("--precision",choices=["fp32","bf16"],default="fp32");p.add_argument("--resume",action="store_true");a=p.parse_args()
    token=os.environ.get("HF_TOKEN");repo=os.environ.get("HF_PRIVATE_REPO")
    if not token or not repo:raise RuntimeError("private checkpoint destination is not configured; refusing to train")
    api=HfApi(token=token)
    if api.repo_info(repo_id=repo,repo_type="model").private is not True:raise RuntimeError("private model repository required")
    api.whoami() # auth check; actual write permission verified by canary below
    # Write a non-sensitive unique canary and verify it at the returned revision.
    import tempfile,uuid
    from huggingface_hub import hf_hub_download
    with tempfile.TemporaryDirectory() as tmp:
        probe=Path(tmp)/"checkpoint-storage-probe.json";probe.write_text(json.dumps({"purpose":"private checkpoint write preflight","nonce":uuid.uuid4().hex}))
        name="storage-probes/"+probe.stem+"-"+uuid.uuid4().hex+".json"
        commit=api.upload_file(path_or_fileobj=str(probe),path_in_repo=name,repo_id=repo,repo_type="model")
        downloaded=hf_hub_download(repo_id=repo,repo_type="model",filename=name,revision=commit.oid,token=token,local_dir=str(Path(tmp)/"download"),force_download=True)
        if sha(downloaded)!=sha(probe):raise RuntimeError("storage write/read canary mismatch")
    here=Path(__file__).resolve().parent;out=Path(a.out).resolve()
    cmd=[sys.executable,str(here/"train.py"),"--train",a.train,"--valid",a.valid,"--out",str(out),"--mode",a.mode,"--seed",str(a.seed),"--target-bytes",str(a.target_bytes),"--device",a.device,"--precision",a.precision]
    if a.resume:cmd.append("--resume")
    status=subprocess.run(cmd,check=False).returncode
    cp=out/"checkpoint.pt"
    if not cp.exists():raise RuntimeError("training produced no checkpoint")
    dest=out.parent/(out.name+"-private-"+sha(cp)[:16])
    receipt=package(cp,dest,include_resume=True)
    remote=private_upload(dest,receipt)
    (dest/"private-upload-receipt.json").write_text(json.dumps(remote,indent=2))
    print(json.dumps({k:v for k,v in remote.items() if k not in ("repo","path")}),flush=True)
    if status:raise SystemExit(status)
    if receipt["target_bytes"]<a.target_bytes:raise RuntimeError("incomplete exposure; partial checkpoint preserved")
if __name__=="__main__":main()
