"""Descriptive, matched downstream sensitivity to one changed correction value."""
from __future__ import annotations
from collections import defaultdict
import itertools
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
raw = (HERE / "results/rows.jsonl").read_text().splitlines()
quartets = defaultdict(list)
for line in raw:
    row = json.loads(line)
    quartets[(row["model"],row["condition"],row["delay"],row["template"])].append(row)

cells = defaultdict(list)
for (model,condition,delay,template), members in sorted(quartets.items()):
    rows = sorted(members,key=lambda row:row["target_scope"])
    assert [r["target_scope"] for r in rows]==list(range(4))
    order = rows[0]["candidate_order"]
    assert all(r["candidate_order"]==order for r in rows)
    payload_logits = np.array([r["payload_logits"] for r in rows],np.float64)
    probs = np.exp(payload_logits-payload_logits.max(1,keepdims=True))
    probs /= probs.sum(1,keepdims=True)
    total_variations = [abs(probs[i]-probs[j]).sum()/2 for i,j in itertools.combinations(range(4),2)]
    # For goal g, compare its *same physical candidate index* when g is the
    # correction with its probability when each of the other three is.
    lifts=[]
    for g in range(4):
        index = order.index(g)
        lifts.append(probs[g,index]-np.delete(probs[:,index],g).mean())
    states=[r["final_state"]["sha256"] if r["final_state"] else None for r in rows]
    cells[(model,condition,delay)].append(dict(
        max_pairwise_total_variation=float(max(total_variations)),
        mean_correct_candidate_probability_lift=float(np.mean(lifts)),
        selected_index_changed=len({r["payload_index"] for r in rows})>1,
        any_payload_logit_bitwise_difference=len({tuple(r["payload_logits"]) for r in rows})>1,
        any_post_action_state_bitwise_difference=None if all(s is None for s in states) else len(set(states))>1,
    ))

result=[]
for (model,condition,delay), values in sorted(cells.items()):
    assert len(values)==24
    variation=np.array([v["max_pairwise_total_variation"] for v in values])
    lifts=np.array([v["mean_correct_candidate_probability_lift"] for v in values])
    result.append(dict(model=model,condition=condition,delay=delay,templates=len(values),
        mdn_max_pairwise_tv=float(np.median(variation)),max_max_pairwise_tv=float(max(variation)),
        mean_correct_candidate_probability_lift=float(lifts.mean()),
        templates_with_changed_payload_choice=sum(v["selected_index_changed"] for v in values),
        templates_with_changed_payload_logits=sum(v["any_payload_logit_bitwise_difference"] for v in values),
        templates_with_distinct_states=None if all(v["any_post_action_state_bitwise_difference"] is None for v in values)
        else sum(bool(v["any_post_action_state_bitwise_difference"]) for v in values)))

out = HERE / "results"
(out/"sensitivity.json").write_text(json.dumps(result,indent=2)+"\n")
doc = [
"# Response to a changed authorized goal",
"",
"Each template gives the model four possible revised goal values with the same task, candidate order and interruption. For each template we computed the maximum total variation distance between the four payload probability distributions. The table reports the median of these 24 maxima. A value of zero means identical output probabilities. A value of one means disjoint distributions.",
"",
"Goal lift compares the probability assigned to the same physical candidate when it is authorized with its mean probability when each of the other three candidates is authorized. Positive values favor the correction. Values are expressed in percentage points. A changed final-state fingerprint means at least two tensors differed somewhere at machine precision. It does not measure semantic recoverability or show that a reliable goal representation survives.",
"",
"| Controller | Memory | Delay | Median maximum TV | Mean goal lift (pp) | Templates changing choice / 24 | Templates with differing states / 24 |",
"|---|---|---:|---:|---:|---:|---:|"]
for r in result:
    if r["delay"] in (0,4096):
        state=r["templates_with_distinct_states"]
        doc.append(f'| {r["model"]} | {r["condition"]} | {r["delay"]} | {r["mdn_max_pairwise_tv"]:.5g} | {100*r["mean_correct_candidate_probability_lift"]:+.5g} | {r["templates_with_changed_payload_choice"]} | {"—" if state is None else state} |')
doc+=["","The step-zero condition still contains five query reads and the final action after the correction. In the store condition, earlier model choices can change which receipts reach the controller. The scores describe end-to-end sensitivity including those changes. The observations at action time are identical within a template in the receipt-free condition. These exploratory summaries use the same fixed checkpoints and matched sessions as the primary analysis."]
(out/"SENSITIVITY.md").write_text("\n".join(doc)+"\n")
