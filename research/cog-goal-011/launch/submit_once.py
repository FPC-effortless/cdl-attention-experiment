"""Verify locally by default, or transfer exactly once after explicit authorization."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REF="eweewee2/cog-goal-011-semantic-head"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(name, obj):
    path=HERE/name
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)

def main(submit=False):
    build=json.loads((HERE/"BUILD_RECEIPT.json").read_text())
    if sha(HERE/"run.py")!=build["run_sha256"] or sha(HERE/"kernel-metadata.json")!=build["metadata_sha256"]:
        raise ValueError("Prepared driver or metadata changed")
    if any(sha(ROOT/n)!=h for n,h in build["source_files"].items()):
        raise ValueError("Research source changed")
    if not submit:
        print(json.dumps(dict(verified=True,submitted=False,run_sha256=build["run_sha256"])))
        return
    approval=json.loads((HERE/"EXPLICIT_APPROVAL.json").read_text())
    required={"approved":True,"kernel_ref":REF,"run_sha256":build["run_sha256"],
              "provider_timeout_seconds":2700,"conservative_max_gpu_seconds":5400}
    if any(approval.get(k)!=v for k,v in required.items()):
        raise ValueError("Approval must match this frozen job")
    if (HERE/"SUBMISSION_ATTEMPT.json").exists():
        raise RuntimeError("Existing attempt requires inspection")
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi()
    api.authenticate()
    existing=api.kernels_list(mine=True,search=REF.split("/")[1],page_size=100) or []
    if any(k is not None and k.ref==REF for k in existing):
        raise RuntimeError("Kaggle job already exists")
    quota=api.quota_view().gpu_quota
    remaining=(quota.total_time_allowed-quota.time_used-quota.time_reserved).total_seconds()
    if quota.is_pay_to_scale_enabled or remaining<5400:
        raise RuntimeError("Free quota insufficient or paid scaling enabled")
    if not str(api.kernels_status("eweewee2/cog-agent-memory-006-60601/1").status).endswith(".COMPLETE"):
        raise RuntimeError("006 reference mount unavailable")
    attempt={**required,"remaining_free_gpu_seconds":remaining,"time_unix":time.time()}
    with (HERE/"SUBMISSION_ATTEMPT.json").open("x") as f:
        json.dump(attempt,f,indent=2);f.write("\n")
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for name in ("run.py","kernel-metadata.json"):
            (folder/name).write_bytes((HERE/name).read_bytes())
        try:
            response=api.kernels_push(tmp,timeout="2700",acc="NvidiaTeslaT4",no_run=False)
        except BaseException as err:
            write("UNCERTAIN.json",dict(error=type(err).__name__,retry=False))
            raise
    result=dict(ref=response.ref,version_number=response.version_number,kernel_id=response.kernel_id,
                url=response.url,error=response.error,time_unix=time.time(),run_sha256=build["run_sha256"])
    write("LAUNCH_RECEIPT.json",result)
    print(json.dumps(result))
    if response.error or not response.kernel_id or not response.version_number:
        raise RuntimeError("Provider did not accept job")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--submit",action="store_true")
    main(parser.parse_args().submit)
