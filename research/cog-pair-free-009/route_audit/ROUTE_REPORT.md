# COG009: learned-route diagnostic on trained006 COG

On the two previously inspected diagnostic panels, trained006 COG selected the **background associative role on every one of 2,112 action-phase events**. Its direct-slot read/write path was therefore inactive at those events in both COG layers. This is a concrete routing observation, not proof that no earlier direct-memory information influenced the action or that routing alone caused the failed task results.

The analysis reused 64 existing teacher-trajectory episode specifications, totaling **22,352 nonpadding events**. No new panel specifications, 008 future-panel observations, fitting or optimizer updates were used. All 18 frozen 006 source files and the completed COG checkpoint were verified. CPU inference took **3.96 seconds** on Torch 2.15.0+cpu with one thread.

## What was counted

The controller computes `roles(encoder(observation))` once, splits its 20 outputs into 4 role logits, 8 direct-address logits and 8 payload logits, then supplies the same role/address tensors to both layers. We counted the exact hard selections `argmax(softmax(logits))`, excluding padding. The four observable phase bits partitioned every valid event. Chunking the observations into 128-event blocks, as in the existing probe, produced identical hard route choices to the full batch.

These routes do not directly consume the native recurrent state. However, the observation includes the current public packet and the previous external-store read receipt. Current-observation routing therefore does not mean that the observation contains no information from memory.

| Role index | Implemented selection |
|---|---|
|0|Background associative delta channel|
|1|Write learned payload to one direct slot|
|2|Read one direct slot|
|3|Write zero to one direct slot|

Role names describe arithmetic, not externally supervised semantic labels. Every event also computes an address argmax, but that address is not selected for direct output/write when role 0 is active. The JSON preserves both all-event and direct-selected address distributions; the table below uses direct-selected addresses.

## Observed routing

| Existing panel | Observable phase | Events | Background0 | Payload write1 | Direct read2 | Zero write3 | Direct-selected address counts0–7 |
|---|---|---:|---:|---:|---:|---:|---|
| Prior ID panel | update | 1,616 | 1,247 | 201 | 43 | 125 | [107, 40, 4, 117, 49, 19, 10, 23] |
| Prior ID panel | read | 5,280 | 4,207 | 409 | 162 | 502 | [2, 82, 0, 851, 75, 0, 60, 3] |
| Prior ID panel | action | 1,056 | 1,056 | 0 | 0 | 0 | [0, 0, 0, 0, 0, 0, 0, 0] |
| Prior ID panel | delay | 6,400 | 6,107 | 0 | 0 | 293 | [149, 23, 0, 121, 0, 0, 0, 0] |
| Prior family3 short panel | update | 1,664 | 1,312 | 179 | 52 | 121 | [111, 39, 3, 113, 37, 18, 13, 18] |
| Prior family3 short panel | read | 5,280 | 4,021 | 417 | 182 | 660 | [1, 96, 0, 949, 152, 0, 55, 6] |
| Prior family3 short panel | action | 1,056 | 1,056 | 0 | 0 | 0 | [0, 0, 0, 0, 0, 0, 0, 0] |
| Prior family3 short panel | delay | 0 | 0 | 0 | 0 | 0 | [0, 0, 0, 0, 0, 0, 0, 0] |

- Prior ID panel: background role 0 accounted for **12,617/14,352 (87.91%)** of all valid events. During observable read phases, address 3 was selected on **851/1,073 (79.31%)** of direct-selected events.
- Prior family3 short panel: background role 0 accounted for **6,389/8,000 (79.86%)** of all valid events. During observable read phases, address 3 was selected on **949/1,259 (75.38%)** of direct-selected events.
- In the prior ID panel, **293/6,400 (4.58%)** of delay-phase events selected a zero write. This records the update arithmetic; it does not identify what information those learned slots represented or prove that a useful memory was erased.

The all-background action routing and concentrated read-phase address distribution are useful targets for controlled follow-up interventions. Frequency alone does not say which route should have been selected. Historical direct-slot outputs can influence later representations/state through the stacked computation, and background memory can still carry information.

## Sparsity and implementation

Hard one-hot selections make the selected role/address sparse. They do **not** make the present eager implementation sparse in executed work. Each layer still computes its recurrent channel, direct-slot sequence, background projections and delta recurrence before applying masks. This diagnostic counts selections; it does not measure saved FLOPs, conditional kernel skipping, latency or GPU memory.

The panels were generated with teacher memory operations, so the observations differ from those on the learned policy's own failed trajectories. These are post hoc diagnostic frequencies for one trained seed, not new task-completion or generalization evidence.

## Provenance and reproduction

There was no `PHASE_PROBE_PANEL.json` file. The explicitly permitted fallback used `ID_PHASE_PROBE_PANEL.json` and `SHORT_DIAGNOSTIC_PANEL.json`. The short panel's specifications also match the `fresh_specs` stored in the prior `PHASE_PROBE.json`.

| Panel | Existing seeds | Families | Delays | Declared specification SHA-256 |
|---|---|---|---|---|
| Prior ID panel | 606130000–606130031 | [0, 1] | [0, 16, 64] | `64edf66dc7dccf4825462e98d10eec6e9d5e69d56d59f8b364d74206df1c3719` |
| Prior family3 short panel | 606120000–606120031 | [3] | [0] | `9a3c23395137c005ccc9e7b03ef4829c89b7c763e2582a4eb2346ad25f631d66` |

Checkpoint SHA-256: `28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273`. Its original fit consumed 2,097,152 nonpadding training events; this diagnostic added zero training exposure.

`ROUTE_COUNTS.json` retains every seed, per-episode/per-phase joint role-address counts, exact batch feature/valid-mask/selection hashes, teacher-batch digests and full source hashes. Reaggregation checked all phase totals against all 64 episodes and all four generated batches; **10,000 padded positions** were excluded.

Reproduce: `/tmp/cog003_status_venv/bin/python cog_pair_free_009/route_audit/route_audit.py`. Reaggregate and rebuild this report: `python cog_pair_free_009/route_audit/verify_and_report.py`.
