# Native COG memory-comparison continuation study

This is an executable, matched **continuation** study. It is not a completed result, not a from-scratch architecture ranking, and not the attachment's full attention/GRU-controlled study. Writing or importing `train.py` starts no fit. No scientific training run was executed while preparing this harness.

## Question and controls

Does adding several causal reads of native COG's existing fixed state, followed by directed nonlinear comparisons, improve prediction or memory-composition tasks beyond joint access, additional queries, independent row processing or equally sized ordinary native capacity?

| Arm | Change from the same pretrained native COG |
|---|---|
| `original` | Continue the original dense native model |
| `joint` | Added zero-initialized residual can access the existing ungated slot and associative read together |
| `pooled` | Two new associative reads and two soft slot reads, followed by mean pooling |
| `linear` | The same four reads with ordered flattened linear readout; controls for the content path used by nonlinear variants |
| `independent` | Ordered content path plus shared independent nonlinear processing of each row |
| `pairs` | Ordered content path plus shared nonlinear processing of all 12 directed non-self pairs |
| `pairs_cycle` | Same parameters as pairs, but only four fixed directed-cycle pairs are computed |
| `wider` | Widen the two existing FFNs to match pairs' parameter count as closely as 258-parameter increments permit |

Every arm starts with the same recovered seed-8242 TinyStories checkpoint. New output projections are zero initialized; ordinary FFN widening sets its new output columns to zero. Original backbone weights remain trainable. These initializations are function-preserving in real arithmetic, with the expected floating-point differences checked separately. The multi-read operator leaves the same layer's write recurrence unchanged. Later layers naturally receive any learned changed residual.

Use continuation seeds **9401, 9402 and 9403** for the data order and extension initialization, paired across arms. These are **three continuation/order seeds from one common pretrained seed**, not three independent pretraining seeds. Eight native arms × three continuation seeds would be 24 continuations. That count must not be confused with the attachment's proposed eight-architecture study, which includes attention and GRU and would require compatible from-scratch budgets or equally qualified pretrained controls. Those external baselines remain pending.

### First resource-bounded panel

The first planned execution uses **original, independent, pairs and wider**, continuation seed **9401**, and **8,192 updates = 33,554,432 additional targets per arm**. It is selected to test the proposed interaction against both independent row processing and ordinary added native capacity within the available GPU allocation. It is a one-seed continuation panel, not the full 24-fit native study and not the attachment's attention/GRU comparison.

Use `--total-steps 8192` on every arm, so warmup/cosine cover that complete declared budget. This is not merely an 8,192-step prefix of the 28,217-step default schedule. The source checkpoint's prior exposure remains separate. The launch plan pairs original→pairs and independent→wider on two GPU workers; a fixed wall-time cap can leave later arms partial. Such arms are reported at actual completed exposure and compared only at shared retained milestones. Job order is not selected from development outcomes.

## Data identity and exposure

`train.py` requires and rehashes the original data, refusing substitutions:

- Training tape: `stream.u16`, 924,588,878 bytes, SHA-256 `6f77f51e4a9f1bbfe1a9ee43c57af97ad5e7f3a819a2ed324510f5ce63894915`.
- Pack manifest: SHA-256 `cc686a89e123bd8c6e0f6ddb0b6efab64655a1e2f35909d14f328c4dc10106e0`.
- Reused development panel: SHA-256 `988970f0dd53bc8b4b80bc045d749d0e3f3a761e1c9dfa12aaa0acf1139a1d91`, 192 windows and 24,576 next-token targets. It is evaluation-only.
- Starting checkpoint: SHA-256 `54f5195d2f7f9b09055810f10a1f4eb1e2d81ce983939ec1bccb0963093305e9`.

The default continuation budget is **115,576,832 additional targets per fit**, exactly 28,217 updates × 32 windows × 128 targets. A seed deterministically permutes the complete 128-target training-window pool; all arms with that seed consume the same ordered windows. The final incomplete **38-target** window is explicitly omitted from this continuation pool. This small protocol difference from the source trainer avoids padded exposure discrepancies and is recorded in every fit identity; it does not modify the source tape. The source checkpoint's prior 115,576,832-target exposure is separate from the new budget and is retained as provenance.

Training resets carried state for every independent 128-token window, matching the source training granularity. Development data never enters a gradient computation, calibration fit or parameter update. The reserved final panel is not loaded by this harness. Repeated development loss is diagnostic and cannot become fresh-confirmation evidence.

## Fixed continuation recipe

| Setting | Value |
|---|---|
| Optimizer | Fresh AdamW; original optimizer state is not migrated |
| Trainable parameters | All original and new parameters |
| Peak learning rate | 0.0003 |
| Minimum learning rate | 0.00003 |
| Schedule | Linear warmup over 2% of declared full steps, then cosine decay |
| AdamW betas | (0.9, 0.95) |
| Weight decay | 0.01 |
| Gradient clipping | Global norm 1.0, fail on nonfinite norm |
| Batch and context | 32 × 128 = 4,096 targets/update |
| Microbatch | 4 by default, accumulated to the same batch |
| Vocabulary loss | All 50,257 classes, exact cross-entropy; 128-row checkpointed head chunks |
| Arithmetic | FP32; TF32 disabled; deterministic PyTorch operations required |
| Checkpoint cadence | Every 128 steps and at the requested stage boundary |
| Retained milestones | Every 1,024 steps and at the declared full endpoint |
| Development cadence | Step 0, every 1,024 steps, and each requested stage boundary |

The learning rate is an explicit conservative continuation choice, not a previously established optimum. Use the same recipe for every matched arm. `--pair-projection concatenated|factorized` is also bound into the fit identity; the factorized option changes execution of the comparator's first affine projection without changing its parameter count. Select and record the implementation before training. Any changed learning rate, microbatch, budget, source code or runtime produces a different strict fit identity and cannot silently resume an existing fit. The full LR schedule depends on the declared total budget, never on an intermediate `--until` boundary. Staged execution therefore does not restart warmup or silently change the trajectory.

## Execution and resume

Example only; this document does not imply it was run:

```bash
python train.py --arm pairs --seed 9401 \
  --data /path/to/verified/full003 --checkpoint /path/to/cog-8242.resume.pt \
  --out /path/to/memory-compare-003 --device cuda --until 4096

# Continue the same fit and fixed LR schedule to its full budget.
python train.py --arm pairs --seed 9401 \
  --data /path/to/verified/full003 --checkpoint /path/to/cog-8242.resume.pt \
  --out /path/to/memory-compare-003 --device cuda --until 28217
```

Use `--validate-only` to verify the exact inputs/configuration and write a fit manifest with zero updates. `--train-only` disables development reads and changes the fit identity; it must be selected consistently across comparable arms. A smaller `--budget-targets` creates a distinct declared study budget, not an equivalent full-budget result. An intermediate `--until` is a partial run, and receipts mark full completion only at the declared endpoint.

`--total-steps` is an equivalent, mutually exclusive way to declare the full budget, at 4,096 targets per update. For the first four-arm panel, pass `--total-steps 8192 --until 8192`. `--max-seconds` limits an invocation's wall time, including input verification, model setup and initial evaluation. Its default `--checkpoint-grace 60` reserves a minute for saving. SIGTERM/SIGINT and the wall reserve request a stop at a completed optimizer-step boundary; the harness saves atomically and reports `stopped_because`, completed exposure and `training_complete=false` unless the declared endpoint was actually reached. A launcher must still allow this grace period before force-killing a process.

Checkpoint payloads bind model, optimizer, Torch CPU/CUDA RNG, Python RNG, NumPy RNG, exact window-order hash, source hashes, data identities, runtime, configuration, completed steps and exposure. Saves use a flushed temporary file followed by atomic replacement. A nonblocking file lock rejects two processes targeting the same arm/seed. Checkpoint SHA-256 and completion status are written to a separate receipt. Validation restores RNG afterward, and training-mode state is restored, so extra stage-boundary evaluation does not intentionally change the fit trajectory.

Fixed 1,024-step checkpoints are retained immutably in addition to the latest checkpoint, so a wall-limited arm can be compared with another arm at the same exposure using actual weights. The four complete 8,192-step arms would retain roughly 1.5GB of milestone weights/optimizer state, plus latest checkpoints. Receipt peak-allocation fields record the maximum CUDA allocation during training steps (including persistent model/gradient/optimizer tensors), not development-only peaks or process RSS.

The manifest/implementation includes resume machinery; **actual cross-interruption model-and-optimizer trajectory equivalence must still be checked before scaling**, using source-qualified training inputs. Syntax and configuration/RNG helper checks are not a substitute for that execution test. No random-data optimizer smoke fit was performed here.

## Evaluation and decision rules

Report all planned arms and all completed/partial/failed continuation seeds. Use the final declared-exposure checkpoint, never the best development checkpoint or development-dependent early stopping. Record per-window language losses; gains must be paired within continuation seeds and windows, with the common pretrained seed limitation explicit.

Language loss alone does not establish relational memory use. Before claiming that the comparison operator helps for its intended reason, evaluate source-qualified retrieval, entity bindings, corrections/conflicts, multi-memory composition and unseen combinations, with increasing distractors/occupancy. Include a partner-mismatch intervention preserving individual row contents to test whether correct relationships matter. These additional evaluation panels and optimized attention/GRU controls are not implemented by this training harness and remain study requirements.

Measure allocated parameters, carried-state bytes, training peak memory/throughput, serving prefill across prompt lengths, single/batched decode and temporary workspace separately. Matching parameter count is not matching FLOPs, state or latency. `pairs_cycle` tests one static sparse comparison graph; it does not establish learned sparse routing or sparse associative storage. A useful result must survive the independent-row and wider-native controls, then the external architecture baselines, under the relevant resource budgets.

No arm is promoted to the trained release merely because zero-initialized compatibility or engineering tests pass. The present harness is a reproducible way to obtain the missing trained evidence.
