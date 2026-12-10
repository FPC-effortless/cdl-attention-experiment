# Resource trajectories: actual shadow work and hypothetical paths

Date: 10 December 2026. Scope: offline accounting over authenticated historical telemetry and explicit synthetic fixtures. No model, GPU, scheduler or protected evaluation is executed.

## API

```python
from trajectory_cost import assess_trajectories, from_walsh_archive, for_seed

ledger = from_walsh_archive("historical_inputs/WALSH002_gpu_equal_time.json")
result = assess_trajectories(ledger, policy_paths)
one_seed = for_seed(ledger, 17)
```

The archive adapter accepts only the pinned Walsh SHA-256 `aad46aa9a1c6fba06e74f7b4e560c9b9e496a0def4fa44bab1263fed7c920699`. A generic trajectory ledger may instead be supplied, but its declared source digest does not independently authenticate its origin. The parent commitment/evidence workflow must establish that custody.

A path is an object with `policy_id`, optional `status`/`reason`/`final_horizon_reached`, and `stages`. Each stage contains `rung` and `active_ids`. Those are the configurations paid to **reach** that rung, before the decision at that rung. Every selected configuration expands to every seed declared for it in the ledger. A policy cannot select a favorable subset of one configuration's seeds.

The selected path reaches the final horizon. A policy that has paid for observations and subsequently abstains retains its partial stages and known cost. A policy known to be ineligible before any path is available uses `stages: null`; its cost is unavailable, not zero. Hypothetically eliminated configurations cannot reenter, stage rungs cannot repeat or decrease, and missing observations are not interpolated.

## Actual all-arm accounting stays fixed

`actual_all_arm` is computed from the complete declared candidate/seed inventory, independently of all policy paths. The path list cannot reduce actual training, exposure, local elapsed time or budget. A failed or incomplete trial retains the latest recorded paid work as a known subtotal, while full-panel totals remain null. Work after its last checkpoint may be unobserved. This is why missing full evidence must not be replaced with a zero-cost fit.

The actual output separates recorded training seconds, active-device training seconds, training targets by unit, warm-up presentations, complete local fit durations, full-fit phase measurements, unclassified local residual time, and separately measured job events. Inclusive local duration is not added to its phase components as another charge. Shared bootstrap/replay events are counted once and cannot declare themselves already included in fit totals.

Different GPU models retain separate totals. Summed GPU-seconds are physical active-device-time arithmetic; they do not establish equal FLOPs, price, capability or productivity. Device count is multiplied once. Unknown device counts preserve an unknown GPU-time total. UTF-8 byte targets and subword targets are not added as one exposure; training, evaluation and warm-up counts retain separate unit groups.

The trajectory module cannot establish allocation occupancy, a provider bill, CPU/storage/network cost, lifetime selector acquisition cost, integrated energy or executed FLOPs. Those values remain null. Complete monetary accounting belongs in the separately supplied resource ledger and expected attempt/invoice inventory. This module does not turn the known local training clock into a claim of complete cost.

## Conditional policy work

For each configuration and seed, the module reads cumulative quantities only at the path's recorded checkpoints. Stage work is the difference from that fit's previously charged cumulative quantity. Overall work counts each fit's final paid cumulative observation once. A fit that stops hypothetically at 15 seconds is not charged its actual later 30/60-second work in the hypothetical path; its actual full work remains in `actual_all_arm`.

At a nominal training-seconds rung, a known observed training counter must have reached that rung. At a training-target rung, the known target count must reach it. This prevents a row labeled “15 seconds” with zero actual seconds from making a policy appear cheaper. Step-boundary overshoot is preserved. Unknown counters remain unknown and cannot supply a free rung.

The distinctions can be checked with the five-arm, three-seed synthetic fixture:

| Hypothetical path | Synthetic training seconds | Meaning |
|---|---:|---|
| Two selected before any run | 360 | Six complete fits; no mandatory prefixes for the other nine |
| All five to 15, then two to 60 | 495 | 225 seconds of prefixes plus 270 seconds of continuation |
| Five to 15, three to 30, two to 60 | 540 | Incremental stages 225, 135 and 180 seconds |
| All five through four prefixes at 10/20/30/40, two to 60 | 720 | All four prefix points are paid before extrapolation |
| All five to 15/30, then fit abstention | 450 | Paid observations remain charged; no finalist or completed-selector claim |

These are fictional arithmetic inputs, not COG costs or timing measurements. A 495/900 training fraction reproduces the familiar nominal 45% difference for that assumed schedule. It still produces zero budget credit and null realized savings.

Unknown prefix evaluation/checkpoint seconds are not obtained by prorating complete-fit overhead. Cumulative evaluation target counts can be known even when their timing is unknown. If a path skips an intermediate **decision**, the cumulative recorded endpoint still includes any intervening evaluation that occurred on the unchanged archived trajectory. Optimizing that evaluation schedule would be a different intervention whose cost has not been measured here.

All hypothetical outputs retain null complete cost, null cost upper bound, null pause/resume/controller overhead and null hypothetical makespan. The full-run overhead of an uninterrupted archived run is not a bound on a future interrupted run. For a partial path, even the full-panel training fraction is withheld, because the selector has not produced a complete continuation plan.

## Authenticated Walsh panel

The pinned archive contains five configurations and three seeds, each with 15/30/60-second snapshots. It ran on one active **NVIDIA RTX PRO 6000 Blackwell Server Edition** device per fit. It is not the separate T4 numerical gate. The recovered values are:

| Recorded quantity | Value |
|---|---:|
| Completed fits | 15 |
| Training seconds summed across fits | 901.140723917 |
| Scientific training targets | 486,866,944 UTF-8 byte targets |
| Warm-up presentations, separately counted | 983,040 |
| Local fit-duration sum | 996.541713326 seconds |
| Separate bootstrap duration | 21.522516551 seconds |
| Separate same-session replay duration | 47.751936478 seconds |
| Additional replay evaluation targets | 51,660,315 |

The bootstrap's evaluation-target count was not reported and remains unknown. Known fit and replay evaluation targets are retained as subtotals; no complete combined evaluation-target total is claimed for that unmeasured category.

The archive's local timer covers calls through checkpoint creation and explicitly excludes external persistence callbacks and idle pauses. Session timestamps do not exactly share the local timer's boundaries. Neither summed local durations nor their addition to bootstrap/replay provides a measured campaign makespan or billed occupancy.

`for_seed` produces a retrospective seed panel and removes shared job events from that view. The parent must retain the full all-seed ledger separately and must not charge bootstrap/replay once per seed. Such views reproduce the historical study design; they do not redefine prospective seed groups or create independent campaigns.

## Validation and review corrections

The final component suite passed **37 tests**. It covers cumulative/incremental reconciliation, static versus prefix random cost, all-seed expansion, four-point curve cost, paid work after abstention, actual-cost invariance, unit/hardware distinctions, missing/failed fits, unsupported stages, future-cost exclusion, source authentication, nonfinite/overflow rejection and double counting.

Independent review identified two admission errors before finalization: a recorded zero training counter could falsely satisfy a positive nominal rung, and mixed-unit warm-up counts were summed. Both were corrected with regressions. Shared replay evaluation counts were also made explicit. Original historical files remain unchanged.

`accounting_outputs/` contains the normalized full archive ledger, full actual-resource assessment, clearly labeled fixed-ID per-seed arithmetic examples, synthetic path examples, test log, validation digests and a local CPU-resource receipt. The fixed-ID examples use the first two lexicographic configuration IDs solely to verify accounting. They are not recommendations or model-quality policy results. The parent policy engine supplies the actual policy decisions for the integrated study.

The normalization and example process took about 0.0141 local wall seconds and 0.0141 process-CPU seconds in its recorded run. This excludes interpreter startup and final receipt serialization. Energy, currency cost and entire-session tool/research cost were not measured. No GPU work or neural training was launched, and no actual training savings are established.
