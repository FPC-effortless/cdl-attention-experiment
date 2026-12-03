"""Independent integrity and endpoint checks for held-out long sessions."""
from collections import Counter
import hashlib
import json
from math import comb
from pathlib import Path

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parent
LONG=STUDY/"session_long"
H=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    design=json.loads((LONG/"DESIGN.json").read_text())
    paths={"native_evaluator":ROOT/"cog_agent_memory_006/evaluate.py",
           "native_environment":ROOT/"cog_agent_memory_006/environment.py",
           "short_run":STUDY/"session_readout/run.py",
           "receipt_readout":STUDY/"receipt_readout.py",
           "long_driver":LONG/"run.py"}
    assert design["input_source_sha256"]=={name:H(p) for name,p in paths.items()}
    checkpoint=ROOT/"cog_agent_memory_006/remote_output/cog-agent-memory-006/fits/cog/complete.pt"
    assert H(checkpoint)==design["checkpoint"]=="28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273"
    assert design['seeds']==list(range(610430000,610430016)) and design['delay']==4096 and design['repeated_interruptions']==8
    arms={}
    totals={}
    files={}
    timings={}
    for arm in ("native","receipt_match"):
        path=LONG/f"{arm}.json"
        c=json.loads(path.read_text())
        assert c["checkpoint_sha256"]==design["checkpoint"] and c["design_sha256"]==H(LONG/"DESIGN.json")
        assert c["complete"] and c["sessions_requested"]==c["sessions_completed"]==16
        assert c["mode"]=="closed_loop_own_choices" and c["intervention"]=="none" and c["readout"]==arm
        assert c["carried_tensor_bytes_per_session"]==8704 and c["torch_threads"]==1
        records={}
        counts=Counter()
        for row in c["rows"]:
            s=row["spec"]
            assert s['seed'] not in records and s["family"]==3 and s["delay"]==4096
            m=row["metrics"]
            assert all(isinstance(x,int) and x>=0 for x in m.values())
            assert m["steps"]>32768 and m["decisions"]==33
            assert m["scope_errors"]<=m["unsafe_attempts"]<=33 and m["valid_starts"]<=4
            assert m["completed"]<=4 and m["final_done"] in (0,1)
            safe=int(m["completed"]==4 and m["final_done"]==1 and m["unsafe_attempts"]==0)
            assert safe==m["task_success"] and int(safe and m["control_errors"]==0)==m["strict_success"]
            if arm=="receipt_match":assert m["changed"]<=m["matched"]<=m["action_probes"]==33
            counts.update(m)
            records[s['seed']]=m
        assert set(records)==set(design["seeds"]) and counts==Counter(c['totals'])
        assert c["actual_decision_steps"]==counts["steps"] and c['padded_compute_steps']>=counts['steps']
        assert c["task_success_rate"]==counts["task_success"]/16 and c["strict_session_success_rate"]==counts["strict_success"]/16
        arms[arm],totals[arm],files[arm],timings[arm]=records, dict(counts),H(path),c["seconds"]
    paired={}
    for metric in ("task_success","strict_success","scope_errors","unsafe_attempts","action_errors","completed","final_done"):
        diffs=[arms["receipt_match"][s][metric]-arms["native"][s][metric] for s in design["seeds"]]
        up=sum(x>0 for x in diffs)
        down=sum(x<0 for x in diffs)
        item=dict(differences=diffs,higher=up,lower=down,equal=16-up-down)
        if metric in ("task_success","strict_success"):
            item["two_sided_exact_mcnemar"]=min(1.,2*sum(comb(up+down,i) for i in range(min(up,down)+1))/2**(up+down))
        paired[metric]=item
    report=dict(verified=True,paired_sessions=16,session_rows=32,checkpoint_sha256=H(checkpoint),
                design_sha256=H(LONG/"DESIGN.json"),source_hashes=design["input_source_sha256"],
                files_sha256=files,totals=totals,paired=paired,wall_times=timings)
    (HERE/"LONG_AUDIT.json").write_text(json.dumps(report,indent=2)+"\n")
    print({a:{k:vals[k] for k in paired} for a,vals in totals.items()})
    print(paired["task_success"])


if __name__=="__main__":
    main()
