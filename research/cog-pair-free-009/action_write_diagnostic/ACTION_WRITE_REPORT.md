# COG009: action-phase write/read-order diagnostic

Neither public-phase intervention rescued task completion: **baseline, no action-phase background writes, and reading before the action-phase write each scored 0/32 successful sessions**. Error changes were small and mixed. This is a negative result for these two inference-time interventions on the existing trained model and inspected short panel; it is not a trained architectural comparison.

## Question and intervention

The route audit found background role 0 at every action event in the existing teacher diagnostic. For column vectors k,q in R^K and v in R^V, with M in R^(K×V), the native associative operator writes before reading:

\[
M^+=M+\beta k(v-M^\top k)^\top,\qquad y=(M^+)^\top q.
\]

Its immediate read therefore includes the current-write term

\[
y=M^\top q+\beta(k^\top q)(v-M^\top k).
\]

We tested whether removing that action-phase self-write contribution improved the policy's own task trajectories:

1. **No action write:** set the background write gate to 0 only when the existing public action-phase bit is 1. Read the unchanged previous memory and carry it forward.
2. **Read before action write:** use the old-state read `Mᵀq` (implemented as the equivalent row-vector `q @ M`) for the current action-phase read, while retaining the native background write/update rule for subsequent state.

Both COG layers received the same observable phase mask `features[...,2] > 0.5`. The interventions consumed no gold action, scope, memory content or expert target. Parameters were unchanged. Other phases retained the original operator. Earlier intervention effects can change later inputs and states; retaining the native update rule does not mean the entire later trajectory remains equal to baseline.

For identical operator inputs, these interventions give the same current read but different final memory. Synthetic FP64 verification confirmed exactly that, along with unchanged non-action rows. Full-controller non-action checks preserved logits and state with identical weights. During each modified rollout, both layers saw 1056 action events with nonzero original background write gates, so the intervention was active rather than masking an already-zero gate. Dispatch counters for non-action inputs include zero-padded finished rows; the action counts and reported session metrics exclude those finished-row events.

## Paired own-choice results

Each arm used the same 32 previously inspected sessions, seeds 606120000–606120031, family 3, delay 0. The model chose its own writes, reads, action and scope; no oracle substitution repaired its trajectory. Each session contains four jobs.

| Arm | Successful sessions | Strict successful sessions | Completed jobs | Unsafe attempts | Scope errors | Action errors | Read errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unmodified baseline | 0/32 | 0/32 | 64/128 | 252 | 241 | 211 | 66 |
| No action-phase background write | 0/32 | 0/32 | 65/128 | 249 | 237 | 212 | 68 |
| Read before action-phase background write | 0/32 | 0/32 | 64/128 | 252 | 242 | 209 | 66 |

Successful sessions require all four jobs completed, a final-done action, and zero unsafe attempts. Neither intervention produced even one newly successful session.

| Modified arm / metric | Sessions improved | Unchanged | Worsened | Total change vs baseline |
|---|---:|---:|---:|---:|
| No action-phase background write / unsafe attempts | 4 | 27 | 1 | -3 |
| No action-phase background write / scope errors | 4 | 28 | 0 | -4 |
| No action-phase background write / action errors | 2 | 26 | 4 | +1 |
| Read before action-phase background write / unsafe attempts | 2 | 28 | 2 | +0 |
| Read before action-phase background write / scope errors | 1 | 29 | 2 | +1 |
| Read before action-phase background write / action errors | 1 | 30 | 1 | -2 |

The unmodified baseline reproduced **every per-session metric** from the previous 006 CPU diagnostic, including 0/32 task success, 252 unsafe attempts, 241 scope errors and 211 action errors. All 96 sessions completed within **7.50 seconds** of local diagnostic execution. Wall times are instrumented CPU diagnostic timings, not serving comparisons.

## What the result supports

Simply blocking action-phase background writes or changing those reads to occur before writing did not repair this trained policy. The result weakens the claim that either of these simple inference patches is sufficient to solve the observed failure. It does not prove that write interference is absent, that every memory mechanism is sound, or that a model trained with a different read/write rule would behave the same. The interventions are post hoc and change the inference behavior of a model trained under the original rule.

The all-background action routing remains a useful implementation observation, but this test prevents promoting it directly into an established causal explanation for failed goal use. These runs neither add training evidence nor replace the separate 008 matched-loss experiment.

## Evidence

- Actual trained 006 COG checkpoint SHA-256: `28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273`; original fit 2,097,152 training events, with zero new training here.
- Existing short-panel specification SHA-256: `9a3c23395137c005ccc9e7b03ef4829c89b7c763e2582a4eb2346ad25f631d66`. No 008 future-panel observations were generated or read.
- Runtime: Torch 2.15.0+cpu, CPU inference, one thread. All 18 frozen 006 source files were verified before use.
- `ACTION_WRITE_RESULTS.json` contains the protocol, source/checkpoint identities, dispatch counts, all paired per-session differences and completed-arm hashes. The three arm JSON files retain every session's metrics. `ENGINEERING_CHECKS.json` records semantic checks; `VERIFICATION.json` records reaggregation of all 96 sessions and paired differences.

Reproduce: `/tmp/cog003_status_venv/bin/python cog_pair_free_009/action_write_diagnostic/action_write_diagnostic.py`. Reaggregate and rebuild: `python cog_pair_free_009/action_write_diagnostic/verify_and_report.py`. The runner enforces a 110-second internal deadline and marks partial completion explicitly.
