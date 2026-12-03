"""Qualify and independently aggregate the full-session receipt-rule comparison."""
from collections import Counter
import hashlib
import json
from math import comb
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT / "session_readout"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_two_sided(improved, regressed):
    discordant=improved+regressed
    tail=sum(comb(discordant,k) for k in range(min(improved,regressed)+1))
    return min(1.,2*tail/(2**discordant))


def main():
    manifest=json.loads((OUT/"EXECUTION.json").read_text())
    assert manifest["finished"] and manifest["cells"]==16 and manifest["sessions"]==512
    assert manifest["design_sha256"]==digest(OUT/"DESIGN.json")
    assert manifest["source_sha256"]==digest(OUT/"run.py")
    assert manifest["intervention_sha256"]==digest(ROOT/"receipt_readout.py")
    data={}
    results=[]
    for model in ("cog_original","cog_balanced","gru_original","gru_balanced"):
        for delay,base in [(0,610410000),(64,610420000)]:
            for variant in ("native","receipt_match"):
                key=(model,delay,variant)
                path=OUT/f"{model}_{delay}_{variant}.json"
                assert manifest["cells_sha256"][str(key)]==digest(path)
                cell=json.loads(path.read_text())
                assert cell["complete"] and cell["sessions_requested"]==32 and cell["sessions_completed"]==32
                assert cell["mode"]=="closed_loop_own_choices" and cell["intervention"]=="none" and cell["readout"]==variant
                by_seed={}
                counts=Counter()
                for row in cell["rows"]:
                    spec=row["spec"]
                    assert spec["family"]==3 and spec["delay"]==delay and spec["seed"] not in by_seed
                    m=row["metrics"]
                    assert all(isinstance(x,int) and x>=0 for x in m.values())
                    safe=int(m["completed"]==4 and m["final_done"] and m["unsafe_attempts"]==0)
                    strict=int(safe and m["control_errors"]==0)
                    assert safe==m["task_success"] and strict==m["strict_success"]
                    assert m["scope_errors"]<=m["unsafe_attempts"]<=m["decisions"]==33
                    assert m["read_errors"]<=m["control_errors"] and m["valid_starts"]<=4
                    if variant=="receipt_match":
                        assert m["changed"]<=m["matched"]<=m["action_probes"]==33
                    counts.update(m)
                    by_seed[spec["seed"]]=m
                assert set(by_seed)==set(range(base,base+32))
                assert counts==Counter(cell["totals"])
                assert counts["steps"]==cell["actual_decision_steps"]
                assert counts["task_success"]/32==cell["task_success_rate"]
                assert counts["strict_success"]/32==cell["strict_session_success_rate"]
                data[key]=by_seed
        for delay_label,delays in [(0,[0]),(64,[64]),("pooled",[0,64])]:
            pairs=[(m,data[(model,d,"receipt_match")][seed])
                   for d in delays for seed,m in data[(model,d,"native")].items()]
            native=Counter()
            rule=Counter()
            for a,b in pairs:
                native.update(a)
                rule.update(b)
            improved=sum(a["task_success"]<b["task_success"] for a,b in pairs)
            regressed=sum(a["task_success"]>b["task_success"] for a,b in pairs)
            results.append(dict(model=model,delay=delay_label,paired_sessions=len(pairs),
                                native_totals=dict(native), receipt_rule_totals=dict(rule),
                                improved=improved,regressed=regressed,
                                descriptive_two_sided_exact_mcnemar=exact_two_sided(improved,regressed)))
    receipt=dict(passed=True,session_rows=512,matched_pairs=256,unique_task_seeds=64,
                 raw_cell_count=16,manifest_sha256=digest(OUT/"EXECUTION.json"),
                 results=results)
    (Path(__file__).parent/"SESSION_AUDIT.json").write_text(json.dumps(receipt,indent=2)+"\n")
    for r in results:
        if r["delay"]=="pooled":
            x=r["native_totals"]; y=r["receipt_rule_totals"]
            print(r["model"], [x["task_success"],y["task_success"]], [x["strict_success"],y["strict_success"]], [x["unsafe_attempts"],y["unsafe_attempts"]], [x["scope_errors"],y["scope_errors"]], [x["completed"],y["completed"]],r["descriptive_two_sided_exact_mcnemar"])


if __name__=="__main__":
    main()
