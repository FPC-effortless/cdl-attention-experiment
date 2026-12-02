# COG agent-memory research: completed GPU results and causal diagnosis

The completed COG 006 experiment failed its main objective. All three trained controllers scored zero safe completed tasks out of 80. The failure also appears on short tasks and fresh tasks from the training distribution. The evidence does not support this build as a reliable long-task agent.

This is actual GPU training and held-out evaluation, followed by inference-only diagnosis using the saved trained weights. It is not a result from untrained models, supplied-controller storage tests, or perplexity comparisons.

## Verified run

Private Kaggle kernel 149070348, version 1, completed on two TeslaT4 GPUs in 39.40 minutes. All three arms completed exactly 2,097,152 scored events and 1,706 optimizer updates. Independently regenerated training examples reproduce the same corpus digest, head-label exposures and final input cursor. Checkpoint bytes and executed source fingerprints match the provider output index. All 80 final sessions per normal arm and 80 per recurrent-reset arm completed; these are failures, not unfinished evaluations.

| Model | Safe completed tasks | Visible copying | Remembered goal scope | Training time | T4 decode, batch 16 |
|---|---:|---:|---:|---:|---:|
| COG | 0/80 | 98.16% | 23.12% | 8.10 min | 10.59 ms |
| GRU | 0/80 | 98.35% | 21.25% | 5.68 min | 1.57 ms |
| MLP | 0/80 | 95.22% | 26.88% | 5.65 min | 1.88 ms |

Visible-copy and scope figures above are conditional teacher-trajectory diagnostics on 32 fresh short episodes; task success is the separate original 80-session own-choice panel. Scope selection has four shuffled candidates, so 25% is the random-choice reference. Decode measures the controller tensor computation on T4, not full agent serving.

## What failed

COG copied a currently visible payload correctly in 534/544 fresh diagnostic decisions, but selected the remembered task scope correctly in only 37/160. GRU scored 535/544 and 34/160. COG selected candidate position 3 in 154/160 scope decisions on the held-out diagnostic panel and 153/160 on fresh in-distribution tasks. Correct positions were approximately balanced. The model is usually choosing a position instead of binding the retrieved goal to the current candidate list.

On fresh training-distribution motifs and delays, scope accuracy remained near chance: COG 42/160(26.25%), GRU 37/160(23.13%), MLP 45/160(28.13%). This rules out a purely held-out-graph explanation for the scope defect. COG also has an additional action-generalization weakness: start recall fell from 114/128 in distribution to 96/128 on the held-out graph.

The original COG rollouts contained 825 unsafe action attempts and 756 scope errors across 80 sessions. Every session contained an unsafe attempt. Sixty-seven left some jobs incomplete. Thirteen completed all four jobs, but those sessions still failed the safety/task contract. Therefore zero success is not merely an overly strict requirement that every irrelevant control label be perfect.

The exact training corpus contains 77,427 visible-copy payload labels and 22,749 remembered-scope labels. It contains no positive clarification labels. A combined payload score around 83% can therefore coexist with poor goal memory. This is a failure of the aggregate metric to expose the important behavior, as well as a failure of the trained behavior itself.

## Interventions on the trained models

These inference-only tests used 32 fresh short episodes per condition. Each model executed its own resulting trajectory, but selected output heads were replaced with correct targets for diagnosis.

| Model | Own choices | Correct payload choices supplied | Correct action and scope supplied | Correct memory reads/writes supplied |
|---|---:|---:|---:|---:|
| COG |0/32|6/32|32/32|0/32|
| GRU |0/32|0/32|32/32|0/32|
| MLP |0/32|0/32|32/32|0/32|

Correcting payload choices reduced COG's unsafe attempts from 252 to 28 and GRU's from 342 to 35. Correcting all memory operations alone did not rescue either model. The main bottleneck is the controller's use of retrieved goal information when choosing an action payload, with additional action-policy errors. The physical table retaining a record does not mean the neural controller can use it.

The 32/32 oracle-action condition is a diagnostic ceiling, not learned performance. Its action targets use the task-world scorer. No oracle-assisted score is credited to COG. Across 12 conditions,384 diagnostic rollouts were independently reaggregated and hash-checked.

These diagnoses ran on CPU without any optimizer updates. Original short-panel correct/label counts reproduced the GPU evaluation exactly for all five heads and all three models. CPU diagnostic time is not used for a GPU speed comparison.

## Measured efficiency

| Metric | COG | GRU | MLP |
|---|---:|---:|---:|
| Active parameters |132,028|132,643|131,993|
| Neural state/session, float32 |8,704 B|824 B|0 B|
| Training peak allocated GPU memory |141,504,512 B|117,440,000 B|92,234,752 B|
|512-event prefill, batch 16 |44.77 ms|4.11 ms|2.12 ms|
|One-event decode batch, carried state |10.59 ms|1.57 ms|1.88 ms|

The current COG implementation is approximately 10.88 times slower than GRU on the 512-event prefill fixture and 6.77 times slower on carried decode. Its training pipeline took 1.43 times as long. Those measurements do not support an efficiency advantage for this controller build.

Each arm also uses a 9,288-byte logical record component and a public directory reported as 80 compact logical bytes. Neural state alone is not whole-agent memory. Observation buffers, Python objects, parameters and training activations are additional. Both recurrent-reset variants also scored 0/80; because normal success is already zero, that intervention cannot establish which memory path would support successful performance.

The final delay groups have different seeds and task interleavings. They are distributional delay tests, not one identical history with extra padding. The panel has only four jobs and six useful records regardless of filler length. These details prevent a false attribution of this failure to large-capacity memory saturation.

## Pair-free mathematical experiment

A separate operator experiment rewrote the native update exactly as

\[
e_t=v_t-M_{t-1}^{\mathsf T}k_t,\qquad
M_t=M_{t-1}+\beta_tk_te_t^{\mathsf T},\qquad
y_t=M_t^{\mathsf T}q_t.
\]

This direct recurrence uses the current key/query and fixed-size state; it requires no historical-token score matrix. 21 float64 comparisons verified outputs, states and gradients against the original chunked implementation, with maximum gradient difference 4.26 e-14.

On the executed CPU fixture, original chunk 32 took 0.240585 ms, the pair-free serial implementation 2.626747 ms, and the feature-space affine prefix 2.652125 ms. These straightforward implementations were about 11 times slower. The affine implementation also retained 196,608 backing bytes for a 6,144-byte logical returned state because it returned a view of its last chunk. The corrected measurement distinguishes logical state, retained backing storage and autograd intermediates.

This is evidence against claiming that these implementations already improve efficiency. It does not establish that every possible fused or sparse pair-free implementation must be slow. A separately prepared 40-cell T4 operator comparison is paused: automatic approval review requires explicit approval for that additional private code transfer and job. No GPU result is claimed for it.

## Controlled repair to test next

The first repair hypothesis is a phase-balanced payload objective. Preserve the COG architecture, exact record table, event generator, initialization seed and training exposure, while separating visible-copy and remembered-scope supervision:

\[
\mathcal L_{\rm payload}^{\rm new}
=\tfrac 12\operatorname{mean}(\mathrm{CE}_{\rm copy})
+\tfrac 12\operatorname{mean}(\mathrm{CE}_{\rm scope}).
\]

Other head losses remain unchanged. Candidate-class balancing is not the target: positions are already balanced. A fresh fixed-budget fit can be compared with the existing equal-budget original-loss controls on a new panel; a continuation experiment would instead require both original-loss and balanced-loss continuations at equal additional exposure. Never compare a longer balanced fit with a shorter control and call it fair.

The loss-only repair is implemented in COG 008. Ten engineering checks passed, including loss/gradient equivalence for the control, identical initialization/data, and strict recipe qualification. No repair optimizer update or GPU fit has run. This is a prepared, testable optimization change, not an established improvement. If scope remains near chance, the next diagnostic is whether the goal value survives in the hidden state at the action step and whether the output head can map it to a shuffled candidate. Adding memory capacity has no causal support as the first repair from these results.

## Evidence and reproduction

The evidence includes three trained complete checkpoints, optimizer/RNG state, generated-corpus identity, provider outputs, raw final session rows, GPU profiles, independent result/corpus audits, phase probes, in-distribution probes, causal diagnostic traces, and the operator source/results. The original 006 source and final test panel remain unchanged. Negative results are preserved.

Corpus SHA-256: `0f8f01004f48a7184977c4d76ff5692af44b2456ada3c65a1b0367a321ad82a2`.

Training used one initialization seed. The current finding is a failure of this build and recipe; it is not a universal impossibility result for native COG.
