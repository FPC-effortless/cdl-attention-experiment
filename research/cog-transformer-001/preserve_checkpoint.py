"""Fail-closed private HF persistence. No public artifacts; never logs credentials."""
import argparse, hashlib, json, os, re, shutil, tempfile
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file
from model import Config,Model,count

def sha(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def package(checkpoint,out,include_resume=False):
    saved=torch.load(checkpoint,map_location="cpu",weights_only=True);cfg=saved["config"]
    here=Path(__file__).resolve().parent
    for rel,expected in cfg["source_sha256"].items():
        if sha(here.parent/rel)!=expected:raise ValueError("checkpoint source mismatch: "+rel)
    model=Model(Config(**cfg["model_config"]));model.load_state_dict(saved["model"],strict=True)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    # Clone tensors independently to avoid aliasing/strided storage in export.
    weights={n:t.detach().cpu().contiguous().clone() for n,t in model.state_dict().items()}
    if not all(torch.isfinite(t).all() for t in weights.values() if t.is_floating_point()):
        raise ValueError("nonfinite weights")
    file=out/"model.safetensors";save_file(weights,str(file))
    restored=Model(Config(**cfg["model_config"]));restored.load_state_dict(load_file(str(file)),strict=True)
    for n,t in restored.state_dict().items():torch.testing.assert_close(t,weights[n],atol=0,rtol=0)
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    receipt={"checkpoint_sha256":sha(checkpoint),"weights_sha256":sha(file),"config_sha256":sha(out/"config.json"),"parameters":count(model),"step":saved["step"],"target_bytes":saved["seen"],"mode":cfg["model_config"]["mode"],"seed":cfg["seed"],"scope":"verified weight serialization, not model-quality qualification; optimizer not exported"}
    if include_resume:
        shutil.copyfile(checkpoint,out/"training-state.pt")
        if sha(out/"training-state.pt")!=receipt["checkpoint_sha256"]:raise RuntimeError("resume file copy mismatch")
        receipt["resume_sha256"]=receipt["checkpoint_sha256"]
        receipt["scope"]="verified weights and full training-state byte copy; private remote restoration still requires matching runtime"
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2))
    return receipt

def private_upload(folder,receipt):
    from huggingface_hub import HfApi,hf_hub_download
    token=os.environ.get("HF_TOKEN");repo=os.environ.get("HF_PRIVATE_REPO")
    if not token or not repo:raise RuntimeError("private HF destination/token not configured; no upload attempted")
    api=HfApi(token=token)
    info=api.repo_info(repo_id=repo,repo_type="model")
    if info.private is not True:raise RuntimeError("destination not explicitly private; refused")
    prefix=f"cog-transformer/{receipt['mode']}/seed-{receipt['seed']}/step-{receipt['step']}-{receipt['checkpoint_sha256'][:16]}"
    commit=api.upload_folder(repo_id=repo,repo_type="model",folder_path=str(folder),path_in_repo=prefix,commit_message="Verified COG checkpoint "+receipt["weights_sha256"][:16])
    revision=commit.oid
    if not revision:raise RuntimeError("upload returned no pinned revision")
    if api.repo_info(repo_id=repo,repo_type="model",revision=revision).private is not True:raise RuntimeError("repository privacy check failed")
    with tempfile.TemporaryDirectory() as td:
        files=[("model.safetensors",receipt["weights_sha256"]),("config.json",receipt["config_sha256"])]
        if "resume_sha256" in receipt:files.append(("training-state.pt",receipt["resume_sha256"]))
        for name,expected in files:
            path=hf_hub_download(repo_id=repo,repo_type="model",filename=prefix+"/"+name,revision=revision,token=token,local_dir=td,force_download=True)
            if sha(path)!=expected:raise RuntimeError("remote roundtrip digest mismatch")
    # Do not print private repository name; keep it in private local receipt.
    return {"status":"uploaded_private_and_roundtrip_verified","repo":repo,"revision":revision,"path":prefix,"weights_sha256":receipt["weights_sha256"]}

def main():
    p=argparse.ArgumentParser();p.add_argument("--checkpoint",required=True);p.add_argument("--out",required=True);p.add_argument("--upload",action="store_true");p.add_argument("--include-resume",action="store_true");a=p.parse_args()
    if a.upload and not all(os.environ.get(k) for k in ("HF_TOKEN","HF_PRIVATE_REPO")):raise RuntimeError("private HF configuration missing")
    receipt=package(a.checkpoint,a.out,a.include_resume)
    if a.upload:
        remote=private_upload(a.out,receipt)
        Path(a.out,"private-upload-receipt.json").write_text(json.dumps(remote,indent=2))
        print(json.dumps({k:v for k,v in remote.items() if k not in ("repo","path")}))
    else:print(json.dumps(receipt))
if __name__=="__main__":main()
