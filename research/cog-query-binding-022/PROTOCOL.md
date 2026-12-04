# COG-BIND-022 — prospective binding repair

Status: **UNTRAINED ENGINEERING CANDIDATE; NOT SCIENTIFIC QUALIFICATION** (2026-12-04).

## Evidence and hypothesis

The frozen COG-QUERY-SUPERVISION-021 study (PR #161, result SHA 30c78e181d5de60c13d2c7fa3d92ef2beab8993a) completed 36 GPU fits. At full auxiliary contributor supervision COG scored 84.77% strict near complete families and 29.82% on the sixteen-record joint holdout; matched attention achieved 100% and 99.61%. Inference full-request time was 15.07528 ms for COG and 3.29408 ms for attention on the tested eager T4 setting. The experiment did not establish a single failure cause.

Three plausible confounds to isolate: one pooled query drives both ordered read heads; source key address depends on source value; automatic query write contaminates the read operation. Base support-position accuracy can already be high when complete family correctness fails.

## Proposed candidate

Learned three-token local convolution and sigmoid-gated **role-specific** token summaries; no hard-coded query parsing, no target key ID or contributor-position oracle. Independent role-address projections read a fixed 16x8 delta matrix. Source addresses derive only from source keys; payloads only from source values; recurrent global state may see both. Answering does not mutate memory. The stored recurrent + matrix state is 160 FP32 elements (640 B/sample), constant in history length. Prefixes remain packed typed key/value inputs, not natural language.

## Required controlled scientific experiments — NOT YET RUN

Compare at ~24k trainable parameters with the identical 021 source inputs, output supervision, label fractions 0%, 5%, 100%, paired seed exposures, optimizer updates and full cost measurements. Predeclare the experimental matrix, use a new development set and independent reserved final test; report all 5 counterfactual family views and per-seed exact correctness.

Isolate changes, do not promote a combined-only result: (A) role-query composer only, (B) value-invariant address only, (C) no-query-write only, (D) separated value readout only, (E) combined candidate, versus the original COG, plain delta and narrow attention. Same-model frozen interventions can diagnose but are not independent fits. A typed exact store is an information ceiling, not a learned baseline.

Near admission: at least 251/256 complete families in **every** seed. Prespecified exploratory sixteen-record joint target >=95% with a robust paired comparison against relevant matched baselines and no unacceptable reversal/order/value-mutation regression. Support-probe accuracy is not the promotion metric. Report whole latency, prefill, decode, peak memory, serialized state, optimizer/gradient cost, confidence intervals and checkpoint provenance. Separate no-fit controls from scientific GPU fits.

## Engineering-only checks

Local PyTorch 2.10 CPU execution: `python -m unittest -v test_model` -> **4/4 passed**; no training updates. Checks total parameter count, output shape, 640 B/sample live-state size, source-value-invariant addresses, serial/chunk parity, immutable answer state, gradient finiteness, serialization and padding invariance. The candidate has **no measured accuracy, speedup or language quality**. The current prototype is standalone and not the original UNIFIED-020 block; the actual bridge and ablations remain open.

Next: independent code/leakage review and causal ablation harness. No paid GPU, protected TEST, merge, deployment or promotion without admission.
