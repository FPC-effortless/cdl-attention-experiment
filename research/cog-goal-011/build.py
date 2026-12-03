"""Freeze and locally validate the private source-only Kaggle script."""
import base64
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
LAUNCH=HERE/"launch"
BASE=ROOT/"cog_agent_memory_006"
REFERENCE=ROOT/"recovered/evidence/cog040_native_sparse_impl"
KERNEL="eweewee2/cog-goal-011-semantic-head"

def digest(data):
    return sha256(data).hexdigest()

def build():
    receipt=json.loads((ROOT/"cog_agent_memory_008/launch/BUILD_RECEIPT.json").read_text())["source_files"]
    frozen=[name for name in receipt if name.startswith(("recovered/evidence/","cog_agent_memory_005/","cog_agent_memory_006/"))]
    assert len(frozen)==18
    contents={}
    for name in frozen:
        raw=(ROOT/name).read_bytes()
        if digest(raw)!=receipt[name]:
            raise RuntimeError(f"Frozen dependency changed: {name}")
        contents[name]=raw
    for name in ("cog_goal_011/study.py","cog_goal_010/semantic_head/model.py","cog_goal_011/PROTOCOL.md"):
        contents[name]=(ROOT/name).read_bytes()
    if digest(contents["cog_goal_010/semantic_head/model.py"])!="e120e5c39fcf7dfab36d0dd88fa6093c1518b63440d72a3c299174ace28ee183":
        raise RuntimeError("Validated semantic interface changed")
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,"w") as archive:
        for name,raw in sorted(contents.items()):
            info=zipfile.ZipInfo(name, date_time=(2020,1,1,0,0,0))
            archive.writestr(info,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    raw=buffer.getvalue()
    driver=(LAUNCH/"template.py").read_text().replace("__ARCHIVE__",base64.b64encode(raw).decode()).replace("__SHA256__",digest(raw))
    compile(driver,"run.py","exec")
    (LAUNCH/"run.py").write_text(driver)
    metadata=json.loads((ROOT/"cog_agent_memory_008/launch/kernel-metadata.json").read_text())
    metadata.update(id=KERNEL,title="COG Goal 011 Semantic Head")
    assert metadata["is_private"] and not metadata["enable_internet"] and metadata["enable_gpu"]
    assert metadata["kernel_sources"]==["eweewee2/cog-agent-memory-006-60601"]
    (LAUNCH/"kernel-metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    report={"kernel":KERNEL,"payload_sha256":digest(raw),"source_files":{n:digest(x) for n,x in contents.items()},
            "run_sha256":digest((LAUNCH/"run.py").read_bytes()),
            "metadata_sha256":digest((LAUNCH/"kernel-metadata.json").read_bytes()),
            "provider_seconds":2700,"conservative_gpu_seconds":5400}
    (LAUNCH/"BUILD_RECEIPT.json").write_text(json.dumps(report,indent=2)+"\n")
    return report

if __name__=="__main__":
    record=build()
    print(json.dumps({k:v for k,v in record.items() if k!="source_files"}))
