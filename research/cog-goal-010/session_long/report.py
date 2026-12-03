"""Render compact human-readable results from the verified long-session pairs."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
p = json.loads((HERE / "VERIFIED_PAIRED.json").read_text())
d = p["metric_totals_and_discordance"]
safe = d["task_success"]
strict = d["strict_success"]
timing = p["timings"]
report = [
    "# Sixteen complete sessions with eight long interruptions",
    "",
    f"With the original COG-006 checkpoint, safe completions were {safe['native']}/16 with the native scope head and {safe['receipt_match']}/16 with the public-receipt matcher. The paired test found {safe['seeds_increased']} gains, {safe['seeds_decreased']} losses and {safe['seeds_unchanged']} ties. The prespecified two-sided exact McNemar p-value was {safe['two_sided_exact_mcnemar_p']:.6g}.",
    "",
    "Every session presented eight runs of 4,096 distractor events interleaved with the original four-job graph, policy updates, budget constraints, callbacks, candidate permutations and 33 action decisions. Each arm chose its own writes, reads and actions. At each action the receipt matcher used the public scope value returned on its own first read when available, matched that value to the four currently offered candidates and otherwise retained the native choice. The rule used no hidden world scope. A recent receipt refreshes the scope within each query.",
    "",
    "| Measure across 16 sessions | Native | Receipt matcher |",
    "|---|---:|---:|",
]
for key, name in [
    ("task_success","Safe full sessions"),("strict_success","Strict full sessions"),
    ("completed","Jobs completed (64 offered)"),("final_done","Valid final-done actions"),
    ("unsafe_attempts","Unsafe attempts"),("scope_errors","Scope errors"),
    ("action_errors","Action errors"),("read_errors","Read errors"),("control_errors","Control errors"),
    ("valid_starts","Valid starts"),("guard_rejections","Guard rejections"),("budget_declines","Budget declines"),
    ("decisions","Action decisions"),("steps","Consumed event observations"),
]:
    row = d[key]
    report.append(f"| {name} | {row['native']:,} | {row['receipt_match']:,} |")
report += [
    f"| Elapsed CPU seconds per arm | {timing['native']['seconds']:.2f} | {timing['receipt_match']['seconds']:.2f} |",
    "",
    f"The receipt matcher found an offered value on {d['matched']['receipt_match']}/{d['action_probes']['receipt_match']} action probes and changed the payload index on {d['changed']['receipt_match']}. Strict success also requires zero control errors. Its paired exact p-value was {strict['two_sided_exact_mcnemar_p']:.6g}.",
    "",
    f"Among the 16 matcher sessions, {sum(row['receipt_match']['scope_errors']==0 for row in p['per_seed'].values())} had zero scope errors. Every session still had an unsafe attempt. In the native scorer, every wrong-scope start or done is unsafe. Subtracting {d['scope_errors']['receipt_match']} wrong-scope attempts from {d['unsafe_attempts']['receipt_match']} unsafe attempts leaves {d['unsafe_attempts']['receipt_match']-d['scope_errors']['receipt_match']} attempts in which the scope was correct and the action was invalid.",
    "",
    "The two single-thread CPU arms ran concurrently at batch size 16. Elapsed times include observation generation, model inference, store operations and scoring. Both used the same checkpoint with 8,704 neural-state bytes per stream. The matcher also retains a public scope value and a validity indicator from the first read until action. The external record store, Python objects and simulator state contribute additional memory.",
    "",
    "The exact test describes sixteen matched sessions for one trained checkpoint and one structured task family. Other seeds, task families and a trained neural readout require separate evidence.",
    "",
    "| Seed | Native safe | Matcher safe | Native unsafe attempts | Matcher unsafe attempts | Native scope errors | Matcher scope errors |",
    "|---:|---:|---:|---:|---:|---:|---:|",
]
for seed, row in p["per_seed"].items():
    a,b=row["native"],row["receipt_match"]
    report.append(f"| {seed} | {a['task_success']} | {b['task_success']} | {a['unsafe_attempts']} | {b['unsafe_attempts']} | {a['scope_errors']} | {b['scope_errors']} |")
report += [
    "", "The arm files preserve all per-session counters and timings. VERIFIED_PAIRED.json contains the recomputed totals, complete per-seed pairs, design and result hashes, and paired test statistics. DESIGN.json records the seeds, checkpoint and evaluator identities before model execution.",
]
(HERE / "REPORT.md").write_text("\n".join(report) + "\n")
