# COG-BIND-022 — controlled continuation, 4 December 2026

## Evidence class

**Engineering and proposed mechanism only.** **No new scientific fits, CUDA training, accuracy or quality-qualified speedups.** The completed negative COG-QUERY-SUPERVISION-021 study remains frozen at revision `30c78e181d5de60c13d2c7fa3d92ef2beab8993a`; the original 021 source is left unchanged. This PR is stacked on its draft branch, not merged.

## What changed

1. A fully learned role-local composer + stable-key delta memory + read-only answers (`model.py`, earlier candidate).
2. A single-factor `AdditiveRoleBoundCOG` whose **parameter tensors and initialization exactly match 022's delta candidate**; only delta-correction versus additive memory writing changes.
3. A separate 512-byte commutative bank using sum of learned key/value outer products, two learned role reads and an optional **label-free** address orthogonality penalty.
4. Two `CogDirectBlock` 021 causal controls: one removes its automatic query write; another makes **only prefix record addresses** independent of values, and a combined control. These keep the original 021 model's tensor names, initial weights, parameter count and other operations.
5. `bridge021.py` imports the 021 dataset and baselines after **Git-blob identity checks** of its frozen data/model/train sources; covers all seven prior/new model arms and the three 021 controls. Uses only `dev` for model-selection scoring; no 021 TEST panel is opened. Computes strict five-view complete-family accuracy, per-view counts and whole-request metrics, logs fit receipts and checkpoint digests. Its scientific CUDA path requires an external run identity and admission record; *no run has been submitted from this work*.

The 021 control source identity checks use actual pinned Git blob SHAs: `data.py` 42b811776cff3935ff836f04a4476171e2f0c515, `models.py` 9b2d915705d8da226fd5821163d612118a766da2, `train.py` 512905f06a5aab2c331e3e094b19fe71ffdea9ed.

## Engineering verification actually executed

Local Python 3.13, PyTorch 2.10.0+cpu, no CUDA. **13 / 13 unit tests passed** in the local `test_model.py`, `test_ablation.py` and `test_commutative.py` files. The new consolidated GitHub integration/021-control tests have been committed but **not executed in this local environment**, because the complete 021 source tree was not materialized here. Do not describe those as passing. Local tests cover parameter matching; gradient finiteness; stable key independence from record value; exact one-write parity; matrix permutation invariance within tolerance; prefix chunking; state immutability; state serialization; padding; known additive duplicate-key limitation.

A same-host **untrained** PyTorch eager CPU microbenchmark used a single thread, batch one, 100 rounds with randomized arm order, same typed inputs, 30 warmups and separate prefill/query timing. Results are p50 whole-request milliseconds:

| Number of records | 022 delta | Exact-weight additive control | New commutative |
|--:|--:|--:|--:|
| 8 | 0.742 | 0.589 | **0.327** |
| 16 | 1.075 | 0.751 | **0.315** |

Approximate 022-delta to commutative time ratio: 2.27x at 8 records, 3.41x at 16. *These are not Transformer comparisons.* Stored FP32 state is 640 B (022 delta and additive) versus 512 B (commutative). The 8- and 16-record commutative state does not grow with record count. Measurements exclude data generation, tokenizer setup, model loading, accelerator scheduling, energy and any trained quality; randomized order is not a substitute for multiple hardware replications. The benchmark is available in `bench_paired.py` and was reproduced as a direct local Python execution using the same algorithm.

## Mathematical scope

For the additive state, `M = sum_i a(k_i) v_i^T`, source permutation invariance holds **in exact arithmetic**. FP reduction/order causes tiny differences; tests use specified tolerances. If all 16 keys are orthonormal and query address equals the selected key, exact payload recovery follows algebraically. These are conditional properties, not learned-model guarantees. This storage rule is related to established fast-weight / linear associative memory, **not a claimed novel invention**. The bounded 16D bank is not yet a solution for huge key vocabularies, repeated revisions, replacement, deletions, stale facts or multihop reference identity. Delta write semantics differ; the additive duplicate-key negative check is retained.

## Scientific decisions

**No architecture promotion.** Before any GPU fit: an independent test of the committed integration code on the exact 021 source tree, source/checkpoint custody, reviewed budget/admission and a frozen **independent** DEV/TEST split. The 021 TEST distributions and its reported numerical outcomes are already known; they cannot be treated as fresh confirmatory evidence.

Test two scientific questions separately:
- *Causal mechanism:* retrain each exact 021 control at identical source/data/steps/parameter budget; inspect a frozen checkpoint intervention separately from newly trained competence. Compare the no-query-write, stable-address, both, and unchanged COG.
- *Novel candidate:* compare 022 delta and exact-weight additive control to fully commutative, plus original narrow attention/delta. Use 0%, 5%, 100% contributor-label conditions, three paired seeds, all five counterfactual views, raw-dev vs truly held-out TEST, corrected inference cost and state/backing measurements.

Full 021 and 022 share the ~24k parameter target; the three 022 versions are 24,008 / 24,008 / 24,009 parameters respectively. A primary gate of ≥251/256 complete families in **each** seed remains. Aim for ≥95% 16-record joint holdout under preregistered independent qualification; superiority requires competent matched attention/delta controls and paired uncertainty, not only a CPU speed number.

**Remaining open**: exact control adapter end-to-end validation on full 021 tree; role-local-only vs readout-only 021 controls (still confounded when comparing 021 to 022); actual scientific GPU training; held-out real language; native optimized GPU kernel and complete memory/energy accounting. Do not merge or spend automatically.


## GitHub source-tree integration receipt

The dedicated CPU workflow ran successfully **on the GitHub branch containing the actual frozen 021 source**, after the initial local engineering work. Final expanded test run: [COG-BIND-022 GitHub Actions #47402700727](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/47402700727): **20 tests passed, 28 subtests passed in 1.78 s**, on Python 3.12 with pinned Torch 2.10 CPU. It also completed a **two-update, CPU-only, DEV-only smoke** of the new commutative model; strict complete families were 0 at 8 and 16 records, a non-scientific observation from an essentially untrained model. The earlier source-tree run passed 19 tests and 22 subtests. Both runs are engineering, not scientific fits or independent capability validation.

A separate local 100-permutation stress at each of 8 and 16 records used **untrained** weights and exact matching delta/additive parameters. Under a declared allclose logit tolerance 1e-5 relative / 2e-5 absolute: 022 delta preserved logits in **0/100** permutations at each load; same-weight additive and the compact commutative arm preserved logits in **100/100** at each load. The newly added GitHub stress test passed in the expanded Actions run. This tests output-logit invariance, **not classification accuracy or how often predicted class labels change**.

The added workflow itself remains CPU-only and uses no Kaggle, paid accelerator, protected TEST, or external train job. There is no basis yet for claiming 022 improves the quality-adjusted efficiency frontier over the competent 021 attention model.
