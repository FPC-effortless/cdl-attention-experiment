"""Verify every raw environment metric and aggregate paired session outcomes."""
from collections import Counter
from hashlib import sha256
from math import comb
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ("cog_original","cog_balanced","gru_original","gru_balanced")
METRICS = ("task_success","strict_success","unsafe_attempts","scope_errors","action_errors","completed","read_errors","control_errors","valid_starts","final_done","steps","decisions")
DELAY_BASES = {0:610410000,64:610420000}


def raw_table(name, variant):
    rows = {}
    run_times = []
    for delay, seed_base in DELAY_BASES.items():
        filename = HERE / f"{name}_{delay}_{variant}.json"
        raw = json.loads(filename.read_text())
        assert raw["complete"] and raw["sessions_completed"] == 32
        assert raw["readout"] == variant and raw["intervention"] == "none"
        assert [item["spec"] for item in raw["rows"]] == [
            {"family":3,"delay":delay,"seed":seed_base+i} for i in range(32)]
        assert raw["carried_tensor_bytes_per_session"] == (8704 if name.startswith("cog") else 824)
        totals = Counter()
        for item in raw["rows"]:
            r = item["metrics"]
            assert r["task_success"] == int(r["completed"]==4 and r["final_done"]>0 and r["unsafe_attempts"]==0)
            assert r["strict_success"] == int(r["task_success"] and r["control_errors"]==0)
            assert 0 <= r["completed"] <= r["valid_starts"] <= 4
            assert r["decisions"] == 33
            if variant == "receipt_match":
                assert r["action_probes"] == r["decisions"]
                assert r["changed"] <= r["matched"] <= r["decisions"]
            rows[(delay,item["spec"]["seed"])] = r
            totals.update(r)
        for key in totals:
            assert totals[key]==raw["totals"][key]
        run_times.append(raw["seconds"])
    return rows,run_times


def evaluate(a,b,keys):
    n=len(keys)
    row={"paired_sessions":n}
    for metric in METRICS:
        baseline=[a[key][metric] for key in keys]
        revised=[b[key][metric] for key in keys]
        diffs=[y-x for x,y in zip(baseline,revised)]
        row[metric]={"native":sum(baseline),"receipt_match":sum(revised),"sum_difference":sum(diffs),
                "increases":sum(d>0 for d in diffs),"decreases":sum(d<0 for d in diffs),"unchanged":sum(d==0 for d in diffs)}
    for metric in ("matched","changed"):
        row[metric] = sum(b[key][metric] for key in keys)
    g,l=row["task_success"]["increases"],row["task_success"]["decreases"]
    row["exploratory_exact_two_sided_p"]=min(1,2*sum(comb(g+l,i) for i in range(min(g,l)+1))/(2**(g+l)))
    return row


def main():
    receipt=json.loads((HERE/"EXECUTION.json").read_text())
    assert receipt["finished"] and receipt["sessions"]==512
    checks=[(HERE/"run.py",receipt["source_sha256"]),(HERE/"DESIGN.json",receipt["design_sha256"]),
            (HERE.parent/"receipt_readout.py",receipt["intervention_sha256"])]
    for name in NAMES:
        for delay in DELAY_BASES:
            for variant in ("native","receipt_match"):
                checks.append((HERE/f"{name}_{delay}_{variant}.json", receipt["cells_sha256"][str((name,delay,variant))]))
    assert all(sha256(file.read_bytes()).hexdigest()==digest for file,digest in checks)
    summary={}
    for name in NAMES:
        a,a_times=raw_table(name,"native")
        b,b_times=raw_table(name,"receipt_match")
        assert set(a)==set(b) and len(a)==64
        summary[name]={"pooled":evaluate(a,b,sorted(a)), "by_delay":{
            str(d):evaluate(a,b,sorted(k for k in a if k[0]==d)) for d in DELAY_BASES},
            "elapsed_native_seconds":sum(a_times),"elapsed_receipt_match_seconds":sum(b_times)}
    (HERE/"PAIRED_AUDIT.json").write_text(json.dumps(summary,indent=2)+"\n")
    for name,r in summary.items():
        print(name,{metric:(r["pooled"][metric]["native"],r["pooled"][metric]["receipt_match"])
                    for metric in ("task_success","strict_success","unsafe_attempts","scope_errors","action_errors","completed")})
if __name__ == "__main__":
    main()
