# COG-SHADOW-004 — integrated offline selector comparison

**Completed offline work, 10 December 2026. No training, GPU execution, protected evaluation or prospective campaign launch.**

This standalone package runs the supported historical continuation comparisons and clearly labeled synthetic cases through one information-restricted policy engine, event journal, outcome scorer and trajectory ledger. The original static SEARCH results remain separately preserved because their cohort lacks the necessary continuation trajectories. Unsupported policy/cohort combinations return abstention or unavailable values.

## Reproduce

Python 3.10 or newer. All production and test code in this package uses the standard library. Run the commands below from the extracted `cog_shadow_004` directory.

```bash
python -m unittest discover -s . -p 'test_*.py' -v
python run_comparison.py /tmp/cog_shadow_comparison_new_directory
```

Use a new output directory. Files are created exclusively. The runner authenticates all five historical inputs, reproduces the Walsh per-seed panels, verifies eight unchanged reference quantities, records three constructed endpoint worlds with identical prefix choices, and writes local CPU-resource receipts. It cannot call a training service or scheduler.

The final new suite passed **99 tests**: 41 policy, 37 trajectory-accounting, 14 journal and seven outcome checks. The reviewers' targeted reruns overlap these tests and are not additional independent experiments. The retained test log is `validation/test_output.txt`; final replay results are in `validation/final_comparison/`.

## Policy interfaces

`policies.initialize(manifest)`, `policies.advance(manifest,state,prefix_batch)`, and `policies.policy_paths(manifest,state)` implement seven policy IDs:

- `ridge`: externally authenticated prior-data ordering or whole-cohort abstention.
- `random_prerun`: uniform top-two draw before any paid screening.
- `random_after_prefix`: the same draw after charging the common prefix.
- `prefix_loss`: smallest revealed development language loss at a fixed cutoff.
- `successive_halving`: fixed survivor counts at declared resource rungs.
- `learning_curve`: frozen log-time or inverse-square-root regression using at least four preterminal observations.
- `diversity_preserving`: explicit feasible stratum quotas, then prefix-loss filling.

The two random controls share a draw intentionally; they isolate the cost of a mandatory prefix. They are not independent randomized replicates. Every actual configuration remains required to finish, regardless of hypothetical policy choices.

## Information and evidence boundaries

`journal.start` binds the policy manifest, endpoint specification and evidence role. A ranked ridge must reproduce from the unchanged COG-SHADOW-003 selector implementation and pinned historical source. `journal.append_prefix` requires every declared raw candidate/seed observation before computing paired-seed means. It records mean language/time and conservative minimum target exposure, with each raw seed still present. A decreasing individual counter cannot hide behind a rising average.

The policy-visible observation fields are only candidate identity, nominal milestone, measured cumulative training seconds, training targets and language BPB. Extra memory, future-rank or endpoint fields are rejected. Previous policy state is reconstructed from the frozen manifest and legal history before each advance. Hypothetically eliminated arms cannot reenter successive halving, although their actual shadow runs continue.

`journal.append_endpoints` is allowed only after all declared prefix decisions. Every complete endpoint must advance beyond its own last recorded prefix exposure and satisfy the frozen full endpoint. Missing, failed or underbudget records remain incomplete. All seeds must satisfy every language/memory requirement before a configuration counts as a joint qualifier. Missing memory data is not converted into a zero score or a success rate.

The event chain uses canonical JSON, component hashes, exclusive creation and an independently retained head digest. It detects changed history and stale heads. This is local consistency and tamper detection, not write-once storage or an independently trusted timestamp. The journal explicitly supports **historical replay and synthetic fixtures only** and rejects a claimed real prospective campaign. Future training admission and external commitment still require the prior COG-SHADOW-003 protocol and a complete reviewed campaign.

## Resource accounting

`trajectory_cost.assess_trajectories` keeps actual all-arm work invariant while evaluating hypothetical paths. It charges cumulative differences once, expands configurations to their declared seeds, distinguishes training targets from warm-up/evaluation, preserves unit and device identity, and rejects interpolation to unobserved rungs. An extrapolator that fails after paying for prefixes still retains those paid stages. Unavailable policies never become zero-cost successes.

The actual archived fit timers do not establish a provider invoice, allocated idle time, precise campaign makespan, energy or complete policy cost. These remain null. Counterfactual paths retain the unchanged-trajectory assumption; actual pause/resume or scheduling costs have not been measured. Every output keeps budget credit at zero and realized savings null.

## Files to read

- `REPORT.md`: findings, supported comparisons and interpretation.
- `EVIDENCE_PLAN.md`: policy/cohort support matrix and independent review of policy/accounting boundaries.
- `POLICY_METHOD.md`: precise manifest, observation and state-machine interfaces.
- `TRAJECTORY_COST_METHOD.md`: resource schema, cumulative arithmetic and unknown costs.
- `JOURNAL_REVIEW.md`: independent review and corrected per-seed terminal-exposure continuity issue.
- `PROSPECTIVE_INTEGRATION.md`: remaining requirements for a future adequately trained common-cohort comparison.
- `historical_inputs/`: unchanged pinned raw inputs and prior reference outputs, with hashes.
- `validation/final_comparison/`: event journals, retained heads, actual/counterfactual accounting, exact random references and synthetic demonstrations.

The new four-prefix learning-curve rule abstains on the real Walsh archive. Its old two-point exploratory curves remain preserved in the copied prior reference CSV. This package neither erases earlier evidence nor upgrades it to adequate qualification.
