"""Bind a pending independent review template to the verified candidate receipts.
This generates no authorization; all decision fields intentionally remain pending.
"""
import argparse
from pathlib import Path
from corpus import read,write,sha,require
from promote_candidate import EVIDENCE_FIELDS

def prepare(recipe_path,receipt_path,out):
    recipe=read(recipe_path);r=read(receipt_path);m=r["pack_manifest"]
    require(recipe["status"]=="CANDIDATE_ONLY_NOT_ADMITTED" and r["status"] in ("EXACT_REPLAY_AND_CANDIDATE_PACK_VERIFIED_NOT_ADMITTED","SANITIZED_CANDIDATE_PACK_VERIFIED_NOT_ADMITTED"),"unverified candidate")
    require(m["recipe_sha256"]==sha(recipe_path) and m["data_admission"]=="CANDIDATE_ONLY","receipt recipe mismatch")
    if r["status"]=="SANITIZED_CANDIDATE_PACK_VERIFIED_NOT_ADMITTED":
        require(recipe["provenance"]["parent_candidate_sha256"]==r["parent_candidate_sha256"] and all(r["coverage"].values()),"sanitization binding incomplete")
    p=Path(out);require(not p.exists(),"refuse overwrite")
    d={"status":"PENDING_EXTERNAL_REVIEW_DO_NOT_USE_FOR_TRAINING","scope":"48_CALIBRATION_FITS_PRIVATE_RESEARCH_ONLY","codeparrot_substitution_approved":False,"reviewer":"","candidate_recipe_sha256":sha(recipe_path),"candidate_pack_manifest_sha256":r["pack_manifest_sha256"],"candidate_inventory_sha256":r["candidate_inventory_sha256"],"withheld_inventory_sha256":r["partition"]["withheld_inventory_sha256"],"panel_files":r["partition"]["panel_files"]}
    d.update({k:"PENDING" for k in EVIDENCE_FIELDS});write(p,d)
    return d
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("recipe","receipt","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();prepare(a.recipe,a.receipt,a.out)
