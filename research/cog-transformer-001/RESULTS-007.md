# COG-TRANSFORMER-007 — architectural selection and retrieval eligibility

## Measured data-independent cache residency on natural question panel
Source: https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/48920916870
32 SQuAD v1.1 distinct-title cases, held-out WikiText distractors, same frozen panel seed 601. Cache: 64-byte blocks, 8 completed recent blocks, 32 archived blocks. Exact literal case-insensitive answer occurrence block residency at first answer prediction. Counts are not retrieval accuracy.
| Distractor bytes | Complete answer local | Complete answer archive | Complete answer accessible | All occurrences evicted |
|---:|---:|---:|---:|---:|
|128|15|20|32|0|
|768|0|32|32|0|
|1024|0|32|32|0|
|1536|0|31|31|1|
|2048|0|21|21|11|
|2560|0|0|0|32|
|4096|0|0|0|32|
|8192|0|0|0|32|
Local/archive counts can overlap for questions with multiple answer occurrences. At 1536, 30 complete answers remain accessible by last answer prediction. Absence of original blocks does not imply absence of information in recurrent or later contextual representations.

## Decision protocol
- Primary archive-specific distance: 768 and 1024 bytes, where all cases have a complete archived occurrence and none a complete local occurrence. At 1536/2048 report eligibility-stratified results; 2560+ are beyond direct original answer retention. Keep previously preregistered 006 distances as a distinct report, not silently change the original test.
- Use matched seed/exposure comparisons on Native, local hybrid, FIFO, hard and stabilized assisted, GQA with frontend, and standard GQA. Full hybrid isolates the effect of bounded attention. Report evidence/no-evidence correct-answer log likelihood margin and four-option accuracy; archive intervention paired within question. Report case-level and seed-level results. A further trace of selected block IDs and weights, plus matched oracle/sham intervention, is required before calling an eligible failure a routing or representation failure. This audit only establishes eligibility.
- Native remains a primary candidate; a near-zero pilot BPB difference does not prove redundancy or statistical equivalence. Retain hybrid only if quality or latency gains justify state and compute costs at target deployment lengths. Use three seeds as exploratory replicates, not a strong noninferiority test.
- The smoothstep cutoff weight is C1 as a scalar clamped function, not necessarily globally C1 as a score-vector mapping because the order statistic can have kinks. Verify actual score perturbations and precision margins; FP32 boundary arithmetic, BF16 projection effects and learned retrieval quality remain separate.
- Treat current 8M runs as metric telemetry. No reruns launched. The earlier local serialization test succeeded (48920134381), including one-fixture retrieval scoring, which is an engineering smoke test, not quality. The initial full-state extension adds exact private resume-state file and remote hash check; not yet executed.
- Future train_and_preserve.py requires existing explicitly private HF destination and credential, checks auth and writes/reads a non-sensitive canary before training, persists safetensors plus optimizer/RNG state after ordinary process return, including partial runs with checkpoint. Sudden runner termination can still prevent final upload. Credentials unavailable in current session; no actual upload or new training launch. Periodic external snapshots needed for hard-termination protection.
