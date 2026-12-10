# Multi-policy shadow engine

**Scope:** offline decision replay and prospective shadow instrumentation. Every actual candidate remains required to complete. This module has no training, stopping, scheduler, network, model or endpoint-evaluation API. Historical source evidence is unchanged.

## Public interface

```python
from policies import initialize, advance, policy_paths

state = initialize(frozen_manifest)
state = advance(frozen_manifest, state, next_complete_prefix_batch)
paths = policy_paths(frozen_manifest, state)
```

Each call returns a new object; it does not mutate the previous state or supplied batch. Before advancing, the engine deterministically reconstructs the state from its declared manifest and revealed prefix history, then requires exact canonical equality. Altering hypothetical survivors and recalculating a self-checksum therefore does not change the policy without detection. The caller must independently authenticate and retain the earlier observations and state receipts: this reconstruction cannot prove the truth or chronology of a fabricated history.

Canonical JSON uses sorted keys, compact separators, UTF-8, unescaped Unicode, no nonfinite numbers, and a trailing newline. `digest(value)` exposes the corresponding SHA-256 helper.

## Frozen manifest

`synthetic_manifest()` gives the exact schema with explicitly fictional values. Required fields are:

| Field | Meaning |
|---|---|
| `schema`, `campaign_id`, `panel_id` | Contract version and one declared observation panel |
| `observation_mode`, `seed_ids` | One seed, or a declared mean over at least three paired seeds |
| `candidates` | Exact candidate IDs and predefined mechanism strata; no outcome fields |
| `shortlist_size`, `random_seed` | Fixed size two and the precommitted uniform-control seed |
| `resource_unit` | Currently `training_loop_seconds`; not billed GPU-seconds or money |
| `prefix_milestones`, `terminal_horizon` | Strictly increasing preterminal rungs and a later final horizon |
| `prefix_cutoff` | Prefix-loss and matched-prefix random decision point |
| `halving_rungs` | Increasing decision rungs and strictly decreasing survivor counts, ending at two |
| `curve_cutoff`, `curve_form` | Frozen curve decision point and either log-time or inverse-square-root basis |
| `diversity_cutoff`, `diversity_quotas` | Fixed prefix decision and positive counts for explicitly protected strata |
| `ridge` | Externally authenticated ridge status, full candidate ordering or abstention, and decision digest |

The ridge subobject accepts `ranked_structural_support_only` with an exact whole-cohort permutation or `abstain_out_of_domain` with a null order. The generic engine does not fit ridge or independently verify its coefficient/source receipt. That responsibility belongs to the authenticated selector wrapper from COG-SHADOW-003. It retains `caller_rank_independently_verified:false`; an arbitrary supplied checksum alone is not authentication.

For historical Walsh replay, use one panel per archived seed. For a future paired-seed mean, the caller must prove complete raw-seed coverage, common milestones and an appropriate resource aggregation convention before supplying a mean. The engine explicitly does not independently verify aggregation. Mean loss and mean per-seed training time are different quantities from total campaign cost; the accounting layer expands the corresponding candidate obligations to the actual seed inventory.

## Revealed observations and temporal boundary

Every `advance` receives exactly one complete batch, at the next declared prefix milestone, with these fields only:

```json
{
  "config_id": "declared_arm",
  "milestone": 15,
  "training_seconds": 15.02,
  "training_targets": 123456,
  "language_bpb": 2.7
}
```

The values above are an input-shape illustration, not measurements. Each candidate must appear exactly once. Measured cumulative training time must reach the nominal rung but remain strictly before the terminal horizon; target exposure and measured time must increase across successive batches. BPB must be finite and nonnegative. Missing candidates, duplicate identities, future rungs, final endpoints, extra memory fields, protected labels and nonfinite values are rejected. The caller authenticates the actual source, data, recipe, split role and progress records before projection into this narrow view.

All actual arms continue, including arms a virtual halving policy has already removed. Later losses for those removed arms may be present in the full shadow batch, but halving computes its next ranking only from its previously retained IDs. A late improvement cannot silently reenter that hypothetical policy. Earlier static and prefix decisions remain fixed when subsequent observations arrive.

## Policies

| Policy ID | Decision and information | Hypothetical resource path |
|---|---|---|
| `ridge` | Supplied authenticated static ranking, frozen at initialization | Two chosen arms to final horizon; no mandatory paid prefix for rejected arms |
| `random_prerun` | Uniform size-two draw without replacement, frozen at initialization | Two chosen arms to final horizon |
| `random_after_prefix` | The same precommitted uniform draw, activated after a paid common prefix | All arms to the prefix, then the chosen two to final |
| `prefix_loss` | Lowest revealed BPB at the fixed prefix cutoff | All arms to the prefix, then two to final |
| `successive_halving` | Lowest revealed survivor BPB at each fixed rung | All initial arms to first rung; only each virtual survivor set to subsequent rungs |
| `learning_curve` | Fixed-basis least-squares extrapolation from at least four prespecified prefix observations | All arms through the required prefix points, then two to final |
| `diversity_preserving` | Fulfill declared structural quotas, then fill remaining slots in prefix-loss order | All arms to the fixed prefix, then the quota-respecting pair to final |

Using the same random draw before and after screening isolates the cost of requiring a paid prefix. It is not a claim that a new random draw was sampled after seeing losses. The archived earlier study's exact expectation across all random pairs remains a separate descriptive reference; a single committed sample need not equal that expectation.

Prefix scores and curve predictions use deterministic ordering by score and then candidate ID. The static ridge tie policy remains embodied in the externally authenticated full ordering.

## Learning-curve limits

The learning-curve basis is fixed before outcomes. The implementation fits `a + b log(t)` or `a + b / sqrt(t)` by ordinary least squares using every revealed prespecified prefix up to its cutoff. The coordinate is actual measured cumulative training-loop time. A non-improving fitted direction uses the last observed loss; negative forecasts are floored at zero. Prefix residuals are diagnostic only, not calibrated confidence intervals. The engine never compares terminal errors to choose a curve basis.

Four prefix points are a proposed instrumentation minimum, not a theorem or a demonstration of adequate training. The historical Walsh panel has only 15- and 30-second preterminal observations before its 60-second endpoint. Under this new contract, learning-curve selection therefore abstains at initialization. The previous two-point retrospective extrapolation remains preserved as a weaker diagnostic; this stricter eligibility rule does not rewrite that historical evidence or manufacture extra checkpoints.

Numerically indistinguishable transformed coordinates or nonfinite derived fits also cause explicit abstention. If the policy has already funded prefixes, those stages remain in its partial cost path. They are not discarded or converted into zero expense.

## Diversity limits

Quotas may protect a declared subset of strata. The engine reports which strata have no quota and which remain uncovered after selection. A memory-group quota preserves that predefined group, not every architecture inside it and not proven memory competence. Strata are fixed static mechanism metadata; no memory endpoint enters the policy.

If quotas exceed the size-two capacity or request more members than exist in a stratum, the policy abstains as infeasible. For example, preserving all four documented Walsh mechanism groups with only two slots is impossible. The engine does not quietly select two groups and claim complete diversity preservation. A separately stated smaller set of protected groups is a different declared policy.

## Resource-path semantics

`policy_paths` returns entries with `policy_id`, `status`, `reason`, `stages`, and `final_horizon_reached`. Each stage is `{rung, active_ids}` and means the arms funded **to reach** that rung before its decision. A five-to-three-to-two halving schedule therefore starts with all five arms at its first rung. Stage times are cumulative coordinates; accounting must use increments rather than sum cumulative times repeatedly.

For selected policies, the final terminal stage is appended to express their hypothetical full continuation obligation. `final_horizon_reached` means the terminal coordinate is present in that hypothetical path; it does not assert actual model execution. For pending or later-abstaining policies, known funded stages remain present without a final stage. A policy ineligible before any work has `stages:null`. Neither partial nor null paths are successful zero-cost policies, and neither supports a savings calculation. The complete all-arm actual shadow cost is accounted separately from every virtual path.

Every state retains all actual candidate IDs, `actual_early_stopping_enabled:false`, `actual_full_completion_required:true`, zero budget credit and null realized savings. Local decisions have no external timestamp attestation.

## Executed validation

The component suite passed **41 tests in 0.077 seconds**. Coverage includes future/terminal information rejection, complete-cohort requirements, strict progress, no input mutation, reproducible immutable state, no halving reentry, frozen early choices, exact known-function log/inverse-square-root forecasts, noisy uncalibrated curves, infeasible and feasible diversity quotas, preserved paid work after curve abstention, and correct staged resource obligations. A synthetic late-qualified memory identity is kept outside the policy inputs; it demonstrates how a virtual language-only cut can coexist with actual required completion and a structural reservation.

These are CPU software tests and synthetic contracts, not trained COG experiments, policy qualification, GPU measurements or savings evidence.
