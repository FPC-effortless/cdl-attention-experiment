"""Promote an exact candidate pack only after an external, independently reviewed data authorization.
Does not grant authorization; validates the binding supplied by the authorized reviewer.
Run in a private workspace only.
"""
import argparse, json, re, shutil, tempfile
from pathlib import Path
from corpus import read,write,sha,require,verify_pack

APPROVED_RECIPE="APPROVED_FOR_RESEARCH_TRAINING"
REVIEW_STATUS="APPROVED_FOR_WOYENGI_TRAIN_001_CALIBRATION"
EVIDENCE_FIELDS=("rights_evidence","privacy_evidence","dedup_evidence","contamination_evidence","private_custody_evidence","review_authority_evidence")

def is_sha(v):return isinstance(v,str) and re.fullmatch("[0-9a-f]{64}",v) is not None
def validate_review(review,expected):
    require(review.get("status")==REVIEW_STATUS,"external review approval required")
    require(review.get("codeparrot_substitution_approved") is True,"CodeParrot substitution not approved")
    require(review.get("scope")=="48_CALIBRATION_FITS_PRIVATE_RESEARCH_ONLY","review scope mismatch")
    require(review.get("reviewer") and review.get("reviewer")!="NOT_INDEPENDENTLY_REVIEWED","independent reviewer required")
    for k,v in expected.items():require(review.get(k)==v,"review binding mismatch: "+k)
    for k in EVIDENCE_FIELDS:
        v=review.get(k)
        require(isinstance(v,str) and bool(v.strip()) and not any(s in v.casefold() for s in ("pending","not_approved","not reviewed","tbd","unestablished")),"review evidence unresolved: "+k)
    # This is a binding/format check, not cryptographic authentication of the
    # reviewer. The actual review must come from the lab's authorized reviewer.
    return True

def release(candidate_recipe_path,candidate_pack,expected_path,review_path,out):
    candidate_recipe_path,candidate_pack,expected_path,review_path,out=map(Path,(candidate_recipe_path,candidate_pack,expected_path,review_path,out))
    recipe=read(candidate_recipe_path);m=verify_pack(candidate_pack,candidate_recipe_path);e=read(expected_path)
    require(recipe["status"]=="CANDIDATE_ONLY_NOT_ADMITTED" and m["data_admission"]=="CANDIDATE_ONLY" and not m["fixture"] and m["scale"]=="calibration","not the exact unadmitted real candidate")
    require(e["status"] in ("EXACT_REPLAY_AND_CANDIDATE_PACK_VERIFIED_NOT_ADMITTED","SANITIZED_CANDIDATE_PACK_VERIFIED_NOT_ADMITTED") and sha(candidate_pack/"manifest.json")==e["pack_manifest_sha256"] and m==e["pack_manifest"],"candidate receipt mismatch")
    if e["status"]=="SANITIZED_CANDIDATE_PACK_VERIFIED_NOT_ADMITTED":
        require(recipe.get("protocol_id")=="WOYENGI-TRAIN-001-CP-SANITIZED-CANDIDATE" and recipe["provenance"]["parent_candidate_sha256"]==e["parent_candidate_sha256"],"sanitized candidate parent binding mismatch")
        require(all(e["coverage"].values()) and e["training_admitted"] is False and e["protected_test_accessed"] is False,"sanitized candidate integrity incomplete")
    else:
        require(recipe.get("protocol_id")!="WOYENGI-TRAIN-001-CP-SANITIZED-CANDIDATE","unsanitized receipt cannot approve sanitized recipe")
    require(m["inventory_sha256"]==e["candidate_inventory_sha256"],"candidate inventory binding mismatch")
    expected={"candidate_recipe_sha256":sha(candidate_recipe_path),"candidate_pack_manifest_sha256":sha(candidate_pack/"manifest.json"),"candidate_inventory_sha256":m["inventory_sha256"],"withheld_inventory_sha256":e["partition"]["withheld_inventory_sha256"],"panel_files":e["partition"]["panel_files"]}
    require(all(is_sha(expected[k]) for k in expected if k!="panel_files"),"invalid candidate hash")
    review=read(review_path);validate_review(review,expected)
    require(not out.exists(),"refuse overwrite");out.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix=".admission-",dir=out.parent))
    try:
        pack=temp/"pack";pack.mkdir()
        for name,h in m["files"].items():
            shutil.copyfile(candidate_pack/name,pack/name);require(sha(pack/name)==h,"promotion file changed: "+name)
        recipe["status"]=APPROVED_RECIPE
        recipe["protocol_id"]="WOYENGI-TRAIN-001-CP-ADMITTED"
        recipe["corpus"]["status"]="Externally reviewed exact CodeParrot candidate; private calibration only."
        recipe["provenance"]["candidate_recipe_sha256"]=expected["candidate_recipe_sha256"]
        recipe["provenance"]["external_review_sha256"]=sha(review_path)
        write(temp/"recipe.json",recipe)
        shutil.copyfile(review_path,pack/"data_approval.json")
        require(sha(pack/"data_approval.json")==sha(review_path),"review changed during promotion")
        n=dict(m,recipe_sha256=sha(temp/"recipe.json"),review_sha256=sha(review_path),data_admission="APPROVED",
            candidate_pack_manifest_sha256=expected["candidate_pack_manifest_sha256"],withheld_inventory_sha256=expected["withheld_inventory_sha256"],panel_files=expected["panel_files"])
        write(pack/"manifest.json",n);verified=verify_pack(pack,temp/"recipe.json")
        require(verified==n and verified["files"]==m["files"],"promoted data/schedule drift")
        validate_admitted_pack(temp/"recipe.json",pack,verified)
        write(temp/"promotion.json",{"status":"EXACT_CANDIDATE_PROMOTED_BY_EXTERNAL_REVIEW","candidate_manifest_sha256":expected["candidate_pack_manifest_sha256"],"approved_manifest_sha256":sha(pack/"manifest.json"),"approved_recipe_sha256":sha(temp/"recipe.json"),"review_sha256":sha(review_path),"data_files_unchanged":True,"targets_per_fit":m["target_bytes"],"training_dispatched":False})
        temp.rename(out);return read(out/"promotion.json")
    except BaseException:shutil.rmtree(temp,ignore_errors=True);raise

def validate_admitted_pack(recipe_path,pack,m):
    recipe=read(recipe_path);pack=Path(pack)
    require(recipe.get("status")==APPROVED_RECIPE and m.get("data_admission")=="APPROVED" and not m.get("fixture"),"recipe or pack not externally approved")
    p=pack/"data_approval.json";require(p.is_file() and sha(p)==m["review_sha256"]==recipe["provenance"]["external_review_sha256"],"missing immutable data approval")
    expected={"candidate_recipe_sha256":recipe["provenance"]["candidate_recipe_sha256"],"candidate_pack_manifest_sha256":m["candidate_pack_manifest_sha256"],"candidate_inventory_sha256":m["inventory_sha256"],"withheld_inventory_sha256":m["withheld_inventory_sha256"],"panel_files":m["panel_files"]}
    return validate_review(read(p),expected)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("candidate-recipe","candidate-pack","expected","review","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();print(json.dumps(release(a.candidate_recipe,a.candidate_pack,a.expected,a.review,a.out),indent=2))
