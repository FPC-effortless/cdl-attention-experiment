"""Read-only frozen-checkpoint causal diagnosis for the completed COG-021 study.

This is *not* training, a blind test, a scientific validation of a new model,
or a successful ablation fit. It loads only public original full-supervision
COG checkpoints after independent ZIP/manifest/hash verification, copies the
identical trained tensors into source-faithful query-write / source-address
intervention models, and evaluates 021 DEV five-view families.

No protected TEST data, no contributor labels, no gold parse, no model tuning.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import torch
import zipfile
from bridge021 import make as make_bridge, evaluate_dev, PARENT, PARENT_REVISION
from cog021_controls import make_control
from verify_source import assert_pins

ROOT = Path(__file__).resolve().parent
ARCHIVE_DIR = PARENT / "evidence" / "checkpoint-parts"
ARMS = ("021_cog","no_query_write","stable_source_address","both")
SEEDS = (10007,10009,10037)

def sha256(buf):
    return hashlib.sha256(buf).hexdigest()

def read_verified_archive():
    manifest_path=ARCHIVE_DIR/"MANIFEST.json"
    manifest=json.loads(manifest_path.read_text())
    parts=manifest["parts"]
    if len(parts)!=27:
        raise RuntimeError("expected exact 27-part frozen 021 envelope")
    buffers=[]
    for part in parts:
        raw=(ARCHIVE_DIR/part["name"]).read_bytes()
        if len(raw)!=part["bytes"] or sha256(raw)!=part["sha256"]:
            raise RuntimeError(f"PART MISMATCH: {part['name']}")
        buffers.append(raw)
    packed=b"".join(buffers)
    if len(packed)!=manifest["archive"]["bytes"] or sha256(packed)!=manifest["archive"]["sha256"]:
        raise RuntimeError("original 021 archive identity mismatch")
    store=zipfile.ZipFile(io.BytesIO(packed))
    if store.testzip() is not None:
        raise RuntimeError("ZIP CRC check failed")
    names=set(store.namelist())
    manifest_names={x["name"] for x in manifest["members"]}
    if names!=manifest_names or len(names)!=manifest["archive"]["member_count"]:
        raise RuntimeError("original 021 member coverage mismatch")
    for member in manifest["members"]:
        raw=store.read(member["name"])
        if len(raw)!=member["bytes"] or sha256(raw)!=member["sha256"]:
            raise RuntimeError(f"ZIP MEMBER MISMATCH: {member['name']}")
    return store,manifest

def checkpoint_for_seed(store,manifest,seed):
    suffix=f"/cog_labels100_seed{seed}/terminal.pt"
    candidates=[x for x in manifest["members"] if x["name"].endswith(suffix)]
    if len(candidates)!=1:
        raise RuntimeError(f"Expected exactly one original COG full-label checkpoint for seed {seed}")
    m=candidates[0]
    raw=store.read(m["name"])
    checkpoint=torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
    if sha256(raw)!=m["sha256"]:
        raise RuntimeError("Checkpoint changed during load")
    if "model" not in checkpoint:
        raise RuntimeError("Unsupported original checkpoint format")
    return checkpoint["model"],{"path":m["name"],"sha256":m["sha256"],"bytes":m["bytes"]}

def run(families=128):
    torch.set_num_threads(1)
    pins=assert_pins(PARENT)
    store,manifest=read_verified_archive()
    out={"schema":"cog_bind_022.frozen_021_intervention.v1",
         "status":"INFERENCE_ONLY_EXPOSED_DEV_DIAGNOSTIC",
         "source_parent":PARENT_REVISION,"source_git_blobs":pins,
         "archive_sha256":manifest["archive"]["sha256"],
         "seeds":list(SEEDS),"families_per_panel":families,
         "records":[8,16],"auxiliary_fraction":1.0,
         "interventions":list(ARMS),"results":{}}
    for seed in SEEDS:
        weights,identity=checkpoint_for_seed(store,manifest,seed)
        arm_rows={}
        for arm in ARMS:
            if arm=="021_cog":
                model=make_bridge("021_cog",seed)
            else:
                model=make_control(arm,seed,27)
            model.load_state_dict(weights,strict=True)
            model.eval()
            panels={}
            for records in (8,16):
                panels[str(records)]=evaluate_dev(model,seed,"cpu",records,families)
            arm_rows[arm]=panels
            print(json.dumps({"seed":seed,"arm":arm,
                              "dev8":panels["8"]["strict_complete"],
                              "dev16":panels["16"]["strict_complete"],
                              "n":families}),flush=True)
        out["results"][str(seed)]={"checkpoint":identity,"arms":arm_rows}
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--families",type=int,default=128)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if not 8<=a.families<=256:
        p.error("bounded DEV diagnosis requires 8–256 families")
    result=run(a.families)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    temporary=a.out.with_suffix(a.out.suffix+".tmp")
    temporary.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    temporary.replace(a.out)
    print(json.dumps({"finished":"INFERENCE_ONLY","seeds":len(SEEDS),
                      "original_archive_sha":result["archive_sha256"],
                      "dev_test_separation":"DEVELOPMENT ONLY"}),flush=True)
