"""Run the packaged code in isolation on CPU without fitting or opening the future panel."""
import base64
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
LAUNCH=HERE/"launch"
def main():
    importer=importlib.util.spec_from_file_location("launcher",LAUNCH/"run.py")
    driver=importlib.util.module_from_spec(importer)
    importer.loader.exec_module(driver)
    package=base64.b64decode(driver.ARCHIVE_B64,validate=True)
    receipt=json.loads((LAUNCH/"BUILD_RECEIPT.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        assert driver.extract(package,work)==receipt["source_files"]
        assert all(not n.endswith((".pt",".bin")) and Path(n).name!="kaggle.json" for n in receipt["source_files"])
        original=next((ROOT/"cog_agent_memory_006").rglob("cog/complete.pt"))
        cmd="""import json,sys
from pathlib import Path
import torch
import study as s
torch.set_num_threads(1)
s.train.configure_runtime(s.CONFIG.seed)
control=s.qualify(Path(sys.argv[1]),gpu=False)
init=s.initialize_check("cpu")
with s.use_variant():
    assert s.train.build_model is s.semantic_model
    ident=s.train.identity_for(s.CONFIG)
    assert ident["original_identity"]==s.ORIGINAL_ID
assert s.train.build_model is s.models.build_model
assert len(s.PANEL)==len({x["seed"] for x in s.PANEL})==80
# Endpoint fixture uses artificial metrics, with no policy or environment rollout.
def cells(wins):
    return [{"rows":[{"spec":spec,"metrics":{"completed":4 if i<wins else 0,
       "unsafe_attempts":0 if i<wins else 1,"scope_errors":0 if i<wins else 1,
       "control_errors":0 if i<wins else 1,"action_errors":0,"read_errors":0,
       "final_done":int(i<wins),"task_success":int(i<wins),"strict_success":int(i<wins)}}
       for i,spec in enumerate(s.PANEL)]}]
positive=s.result_summary({"original":cells(0),"semantic":cells(6)})
assert positive["registered_objective_met"] and positive["two_sided_exact_mcnemar_p"]==0.03125
assert not s.result_summary({"original":cells(0),"semantic":cells(5)})["registered_objective_met"]
print(json.dumps(dict(source_files=21,original_qualified_locally=True,initialization=init,
        artificial_endpoint_cases=2,cpu_torch=torch.__version__,numpy=s.np.__version__,
        panel_sha256=s.train.digest_json(s.PANEL),mode="engineering_only_no_training")) )"""
        env={**os.environ,"PYTHONPATH":str(work/"cog_goal_011")}
        for variable in ("COG006_REFERENCE_DIR","COG006_RECORDS_DIR"):
            env.pop(variable,None)
        proc=subprocess.run([sys.executable,"-c",cmd,str(original)],cwd=work,env=env,
                            capture_output=True,text=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        result=json.loads(proc.stdout)
    result.update(run_sha256=receipt["run_sha256"],source_archive_sha256=driver.ARCHIVE_SHA,
                  deployable_sources=len(receipt["source_files"]), submitted=False)
    (HERE/"ENGINEERING_CHECKS.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    main()
