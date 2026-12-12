"""Checkpoint-first training entry point. Requires private HF storage before compute."""
import argparse, json, os, sys, tempfile
from pathlib import Path
from huggingface_hub import HfApi
from preserve_checkpoint import package,private_upload,sha
from model import MODES

def main():
    p=argparse.ArgumentParser();p.add_argument("--train",required=True);p.add_argument("--valid",required=True)
    p.add_argument("--out",required=True);p.add_argument("--mode",choices=MODES,required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--storage-policy",choices=["remote-required","ephemeral-smoke"],default="remote-required");p.add_argument("--checkpoint-every",type=int,default=250);p.add_argument("--target-bytes",type=int,default=8_000_000);p.add_argument("--device",choices=["cpu","cuda"],default="cuda");p.add_argument("--precision",choices=["fp32","bf16"],default="fp32");p.add_argument("--resume",action="store_true");a=p.parse_args()
    if a.checkpoint_every<1:raise ValueError("positive checkpoint interval required")
    if a.storage_policy=="ephemeral-smoke":
        # Deliberately bounded engineering mode, never a full quality fit.
        if a.target_bytes>16384 or a.resume:
            raise ValueError("ephemeral smoke permits <=16384 requested bytes and no resume")
        import train
        old=sys.argv[:]
        try:
            sys.argv=["train.py","--train",a.train,"--valid",a.valid,"--out",a.out,"--mode",a.mode,"--seed",str(a.seed),"--target-bytes",str(a.target_bytes),"--device",a.device,"--precision",a.precision,"--eval-every","1","--eval-batches","1","--profile-lengths","512","--decode","2"]
            train.main()
            print(json.dumps({"storage_policy":"ephemeral-smoke","scope":"engineering only; no remote persistence or quality claim"}),flush=True)
        finally:
            sys.argv=old
        return
    token=os.environ.get("HF_TOKEN");repo=os.environ.get("HF_PRIVATE_REPO")
    if not token or not repo:raise RuntimeError("private checkpoint destination is not configured; refusing to train")
    api=HfApi(token=token)
    if api.repo_info(repo_id=repo,repo_type="model").private is not True:raise RuntimeError("private model repository required")
    api.whoami() # auth check; actual write permission verified by canary below
    # Write a non-sensitive unique canary and verify it at the returned revision.
    import uuid
    from huggingface_hub import hf_hub_download
    with tempfile.TemporaryDirectory() as tmp:
        probe=Path(tmp)/"checkpoint-storage-probe.json";probe.write_text(json.dumps({"purpose":"private checkpoint write preflight","nonce":uuid.uuid4().hex}))
        name="storage-probes/"+probe.stem+"-"+uuid.uuid4().hex+".json"
        commit=api.upload_file(path_or_fileobj=str(probe),path_in_repo=name,repo_id=repo,repo_type="model")
        downloaded=hf_hub_download(repo_id=repo,repo_type="model",filename=name,revision=commit.oid,token=token,local_dir=str(Path(tmp)/"download"),force_download=True)
        if sha(downloaded)!=sha(probe):raise RuntimeError("storage write/read canary mismatch")
    here=Path(__file__).resolve().parent;out=Path(a.out).resolve()
    import train, torch
    cmd=[str(here/"train.py"),"--train",a.train,"--valid",a.valid,"--out",str(out),"--mode",a.mode,"--seed",str(a.seed),"--target-bytes",str(a.target_bytes),"--device",a.device,"--precision",a.precision,"--eval-every",str(a.checkpoint_every)]
    if a.resume:cmd.append("--resume")
    original_save=train.atomic_save
    original_argv=sys.argv[:]
    uploaded={}
    def durable_save(obj,path):
        # Do not let training continue past a checkpoint whose remote persistence
        # has not been verified. The previous successful version remains private.
        original_save(obj,path)
        digest=sha(path)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            dest=Path(tmp)/"package"
            # Packaging constructs CPU models. Do not perturb training RNG.
            with torch.random.fork_rng(devices=[]):
                receipt=package(path,dest,include_resume=True)
            remote=private_upload(dest,receipt)
        log={"step":receipt["step"],"target_bytes":receipt["target_bytes"],"checkpoint_sha256":digest,"wrapper_sha256":sha(__file__),**remote}
        # Local private receipt; only redacted fields go to stdout.
        final=out/"private-upload-receipt.json";temp=final.with_suffix(".tmp")
        temp.write_text(json.dumps(log,indent=2));os.replace(temp,final)
        uploaded.update(log)
        print(json.dumps({k:v for k,v in log.items() if k not in ("repo","path")}),flush=True)
    train.atomic_save=durable_save
    try:
        sys.argv=cmd
        train.main()
    finally:
        train.atomic_save=original_save
        sys.argv=original_argv
    cp=out/"checkpoint.pt"
    if not cp.exists():raise RuntimeError("training produced no checkpoint")
    if uploaded.get("checkpoint_sha256")!=sha(cp):
        # Already complete resume or an existing checkpoint: verify remote copy.
        durable_save(torch.load(cp,map_location="cpu",weights_only=True),cp)
    if uploaded.get("target_bytes",0)<a.target_bytes:raise RuntimeError("incomplete exposure; last checkpoint preserved")
if __name__=="__main__":main()
