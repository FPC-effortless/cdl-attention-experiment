"""Prospective native semantic-head comparison using the frozen 006 trainer."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cog_agent_memory_006"))
import evaluate
import models
import observations
import train
from cog_goal_010.semantic_head.model import SemanticScopeCOG, validate_action_candidates

REFERENCE_SHA = "28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273"
CORPUS_SHA = "0f8f01004f48a7184977c4d76ff5692af44b2456ada3c65a1b0367a321ad82a2"
ORIGINAL_ID = "c09138f9f27a7e4bc25a7d75f7e58592c18a129a30ba81ca25ce26b05b0d5c9e"
DELAYS = (0, 64, 256, 1024, 4096)
PANEL = [dict(seed=611170000 + 10000*i + j, delay=d, family=3)
         for i, d in enumerate(DELAYS) for j in range(16)]
CONFIG = train.TrainConfig("cog")
BASE_IDENTITY = train.identity_for


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def semantic_model(*args):
    return SemanticScopeCOG(models.build_model(*args))


def variant_identity(config):
    original = BASE_IDENTITY(config)
    return {**original, "protocol": "semantic-scope-011-v1",
            "original_identity": train.digest_json(original),
            "study_sources": {str(p.relative_to(ROOT)):sha(p) for p in
                (HERE/"study.py", ROOT/"cog_goal_010/semantic_head/model.py")},
            "evaluation_panel_sha256": train.digest_json(PANEL)}


@contextmanager
def use_variant():
    # The trainer runs in a dedicated process. Restore its factory before evaluation.
    old_model, old_identity = train.build_model, train.identity_for
    try:
        train.build_model, train.identity_for = semantic_model, variant_identity
        yield
    finally:
        train.build_model, train.identity_for = old_model, old_identity


def runtime():
    return dict(torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                device="cuda:0", device_name=torch.cuda.get_device_name(0),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                full_precision="float32", cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def qualify(path, variant=False, gpu=True):
    if not variant:
        require(sha(path)==REFERENCE_SHA, "Mounted original checkpoint bytes changed")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    expected = variant_identity(CONFIG) if variant else BASE_IDENTITY(CONFIG)
    require(ck["identity"]==expected and ck["identity_sha256"]==train.digest_json(expected),
            "Source, configuration or schema mismatch")
    require(train.digest_json(BASE_IDENTITY(CONFIG))==ORIGINAL_ID, "Frozen 006 identity changed")
    require(ck["complete"] and ck["counters"]["events"]==2097152 and
            ck["counters"]["updates"]==1706, "Checkpoint exposure mismatch")
    require(train.digest_json(ck["counters"]["corpus_batch_digests"])==CORPUS_SHA,
            "Ordered training corpus changed")
    if gpu:
        require(ck["runtime"]==runtime(), "Exact original training runtime required")
    return ck


def initialize_check(device):
    args = ("cog", observations.FEATURE_DIM, observations.HEAD_SIZES, CONFIG.seed, CONFIG.ff_width)
    a = models.build_model(*args)
    b = semantic_model(*args)
    left, right = a.state_dict(), b.native.state_dict()
    require(left.keys()==right.keys() and all(torch.equal(left[k],right[k]) for k in left),
            "Shared initial parameters differ")
    digest=hashlib.sha256()
    for k in sorted(left):
        digest.update(k.encode())
        digest.update(left[k].numpy().tobytes())
    x, target, _, _, _ = train.make_batch([train.episode_spec(CONFIG,0)],device)
    validate_action_candidates(x)
    # Include an actual supervised action and update in the gradient fixture.
    valid = (x[0,:,2] > .5) & (target["payload"][0] >= 0)
    require(valid.any(), "Engineering fixture lacks a supervised action")
    stop = int(valid.nonzero()[0].item())+1
    x=x[:,:stop]; target={n:v[:,:stop] for n,v in target.items()}
    base = b.to(device)
    logits, _ = base(x)
    loss = models.supervised_loss(logits,target)[0]
    loss.backward()
    gradient=base.native.choices.heads["payload"].weight.grad
    require(torch.isfinite(loss).item() and torch.isfinite(gradient).all().item()
            and gradient.abs().sum().item()>0, "Variant loss/gradient check failed")
    return dict(initial_weights_sha256=digest.hexdigest(), shared_tensors=len(left),
                nominal_parameters=sum(p.numel() for p in base.parameters()),
                payload_weight_gradient_norm=gradient.norm().item(), loss=loss.item(),
                optimizer_updates=0, future_evaluation_sessions=0)


def result_summary(cells):
    by_arm = {name:[row for cell in values for row in cell["rows"]] for name,values in cells.items()}
    for name,rows in by_arm.items():
        require([row["spec"] for row in rows]==PANEL and len(rows)==80,
                f"Incomplete or misaligned panel {name}")
    counts = {name:Counter() for name in cells}; win=loss=0
    for base,var in zip(by_arm["original"],by_arm["semantic"]):
        b,v=base["metrics"],var["metrics"]
        for name,m in (("original",b),("semantic",v)):
            # Recompute benchmark endpoints from primitive metrics.
            for key in ("task_success","strict_success"):
                require(type(m[key]) in (int,bool) and m[key] in (0,1),"Invalid binary endpoint")
            require(type(m["completed"]) is int and 0<=m["completed"]<=4,"Invalid completed-job count")
            require(all(type(m[k]) is int and m[k]>=0 for k in ("unsafe_attempts","scope_errors",
                    "control_errors","read_errors","action_errors","final_done")),"Invalid count")
            strict=(m["completed"]==4 and bool(m["final_done"]) and m["control_errors"]==0)
            require(strict==bool(m["strict_success"]),"Inconsistent strict-success label")
            s=(m["completed"]==4 and bool(m["final_done"]) and m["unsafe_attempts"]==0)
            require(s==bool(m["task_success"]),"Inconsistent task-success label")
            counts[name].update({k:int(m[k]) for k in
                ("task_success","unsafe_attempts","scope_errors","strict_success","completed","action_errors","read_errors")})
        win+=int(v["task_success"] and not b["task_success"])
        loss+=int(b["task_success"] and not v["task_success"])
    n=win+loss
    p=min(1.0, 2*sum(math.comb(n,i) for i in range(min(win,loss)+1))/2**n) if n else 1.
    improves=win>loss and p<.05 and all(counts["semantic"][k]<counts["original"][k]
                                       for k in ("scope_errors","unsafe_attempts"))
    return dict(sessions_per_arm=80, totals=counts, improved=win, regressed=loss,
                two_sided_exact_mcnemar_p=p, registered_objective_met=improves)


def run(output, mount, deadline):
    output.mkdir(parents=True,exist_ok=True)
    require(torch.cuda.device_count()==2 and all(torch.cuda.get_device_name(i)=="Tesla T4" for i in (0,1)),
            "Expected approved 2xT4 allocation")
    torch.set_num_threads(1)
    train.configure_runtime(CONFIG.seed)
    allow=[p for p in mount.rglob("complete.pt") if
           p.parent.name=="cog" and sha(p)==REFERENCE_SHA]
    require(len(allow)==1, "Expected exactly one byte-qualified original checkpoint")
    original_ck=qualify(allow[0])
    init=initialize_check("cuda:0")
    save(output/"preflight.json",dict(original_sha256=sha(allow[0]), runtime=runtime(), **init))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with use_variant():
        fit=train.train(CONFIG,output/"fit","cuda:0",max_seconds=min(1050.,deadline-time.monotonic()-100))
    require(fit["complete"], "Incomplete fit; evaluation withheld")
    fitted=output/"fit"/"complete.pt"
    candidate=qualify(fitted,variant=True)
    require(candidate["counters"]["corpus_batch_digests"]==original_ck["counters"]["corpus_batch_digests"],
            "Ordered batch digest lists differ")
    require(candidate["architecture"]=={**original_ck["architecture"],"semantic_action_scope":True},
            "Unexpected architecture difference")
    save(output/"qualification.json",dict(original_sha256=REFERENCE_SHA,semantic_sha256=sha(fitted),
        events_per_arm=2097152, updates_per_arm=1706, ordered_corpus_sha256=CORPUS_SHA,
        original_identity_sha256=ORIGINAL_ID, semantic_identity_sha256=candidate["identity_sha256"],
        panel_sha256=train.digest_json(PANEL)))
    cells={"original":[],"semantic":[]}
    initialized={}
    for arm,ck,factory in (("original",original_ck,models.build_model),("semantic",candidate,semantic_model)):
        model=factory("cog",observations.FEATURE_DIM,observations.HEAD_SIZES,CONFIG.seed,CONFIG.ff_width)
        model.load_state_dict(ck["model"],strict=True)
        initialized[arm]=model.to("cuda:0").eval()
    # Alternate order across delay cells. Rollout timing includes environment and controller.
    for index,delay in enumerate(DELAYS):
        specs=[s for s in PANEL if s["delay"]==delay]
        for arm in (("original","semantic") if index%2==0 else ("semantic","original")):
            cell=evaluate.closed_loop(initialized[arm],specs,torch.device("cuda:0"),16,"none",deadline-30)
            save(output/f"{arm}_delay{delay}.json",cell)
            require(cell["complete"] and cell["sessions_completed"]==16,"Partial cell; primary result withheld")
            cells[arm].append(cell)
    save(output/"comparison.json",result_summary(cells))


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]))
