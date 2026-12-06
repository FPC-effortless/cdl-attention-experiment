# COG-EXACT-PAYLOAD-023: checkpoint-backed payload transport diagnosis

**Completed 6 December 2026. Development diagnostic; original TEST untouched.**

**Finding:** interference from unrelated stored records is the dominant tested source
of COG-021's sixteen-record failures. The original decoder answers every validation
family correctly when supplied with the clean selected source payloads. Removing
only unrelated payload contributions nearly closes the gap. Isolating the query's
matrix write does not rescue performance. **None of the four selected forward-only
head repairs qualifies for larger-scale training under the prospective gate.**

This implements the [5 December handoff](https://github.com/FPC-effortless/cdl-attention-experiment/pull/162#issuecomment-7447495068)
using the [verified COG-021 checkpoints in PR #161](https://github.com/FPC-effortless/cdl-attention-experiment/pull/161).
The work adds a separate directory; the original source, weights, protocols and
results remain unchanged. No backbone training or protected TEST evaluation occurred.
Closed-form readout fitting **does** update copied output-head parameters; it is not
described as zero-learning inference.

## Main results

Each condition below contains **768 fresh development-validation families**, 256
per original seed. A strict success requires both ordered answers to be correct in
all five views: base, query-role reversal, queried-value edit, unrelated-value edit,
and prefix permutation. This metric is harder than an individual answer or one
base question. Sources: [complete table](evidence/RESULTS.csv),
[analysis and paired intervals](evidence/ANALYSIS.json), and the original raw
`OUTCOMES.json` in the verified evidence archive.

| Intervention | 8-record strict families | 16-record strict families | Interpretation |
|---|---:|---:|---|
| Unchanged native COG | 640/768 (83.33%) | 321/768 (41.80%) | Baseline |
| Disable only query matrix write | 648/768 (84.38%) | 314/768 (40.89%) | Isolated query-write intervention |
| Historical full query-write skip | 637/768 (82.94%) | 296/768 (38.54%) | Also skips the recurrent query update |
| Native + unprotected O4 head | 656/768 (85.42%) | 325/768 (42.32%) | Small, inconsistent repair |
| Native + protected O4 head | 637/768 (82.94%) | 310/768 (40.36%) | No sixteen-record improvement |
| Matrix-only skip + O4 head | 661/768 (86.07%) | 324/768 (42.19%) | Eight-record gain; fails length-shift gate |
| Matrix-only skip + protected O4 | 646/768 (84.11%) | 311/768 (40.49%) | No sixteen-record improvement |
| **Oracle: clean selected payloads** | **768/768 (100%)** | **768/768 (100%)** | Offline decoder/fidelity diagnostic |
| **Oracle: selected contribution only** | **768/768 (100%)** | **767/768 (99.87%)** | Keeps actual selected attenuation |
| **Oracle: remove unrelated contributions** | **768/768 (100%)** | **764/768 (99.48%)** | Keeps other requested record and query terms |
| Unchanged matched attention | 768/768 (100%) | 768/768 (100%) | Actual trained reference |

The oracle rows consume gold contributor positions and offline trace history.
They are not deployable bounded-state inference results. Their purpose is to locate
the failure while holding original weights and downstream decoding fixed.

![Validation comparison with per-seed markers](figures/validation_summary.png)

### Every seed remains visible

Sixteen-record validation strict successes, each out of 256:

| Arm | Seed 10007 | Seed 10009 | Seed 10037 |
|---|---:|---:|---:|
| Native | 107 | 108 | 106 |
| Matrix-only query skip | 107 | 105 | 102 |
| Native O4 | 115 | 105 | 105 |
| Native protected O4 | 99 | 107 | 104 |
| Matrix-only O4 | 116 | 105 | 103 |
| Matrix-only protected O4 | 105 | 106 | 100 |
| Clean payload oracle | 256 | 256 | 256 |
| Unchanged attention | 256 | 256 | 256 |

Native O4 gains only **4/768 families**, or **0.52 percentage points**, at sixteen
records. Its exploratory paired 95% interval is **[-1.04, +2.08] percentage points**.
The matrix-only O4 gain is 0.39 points, interval [-1.69, +2.47]. These intervals
resample whole five-view families within the three fixed seeds. They do not describe
uncertainty over an unrestricted population of training seeds.

At eight records the unprotected heads do improve these panels: native O4 gains
2.08 points and matrix-only O4 gains 2.73 points. Those narrower gains are retained
in the record; they do not solve the sixteen-record failure.

## 1. Exact payload transport, including the query write

The frozen COG block has a 16-by-8 memory matrix. For each observed normalized
address k, tanh payload v and sigmoid gate beta:

```text
A_i = I - beta_i k_i k_i^T
M_i = A_i M_(i-1) + beta_i k_i v_i^T
c_i = beta_i r^T A_T ... A_(i+1) k_i
read = initial-memory contribution + sum_i c_i v_i
```

`payload_transfer.py` computes the coefficients backward, recording each coefficient
before changing the backward read. Coefficients are signed transfer weights, not
probabilities. They need not sum to one. The query is the final write, not an
omitted special case. An independent telescoping sum over actual write residuals
reconstructs the same native message through a different calculation.

The trace calls the original `block.step`; it captures the real normalized keys,
payload projections, gates, memories, query reads and decoder features. Across
**150 trained-checkpoint batches**, native value logits, aggregate logits and support
scores match the untouched source **bit for bit**. The largest absolute discrepancies
over the diagnostic panels were:

| Reconstruction | Maximum absolute error |
|---|---:|
| FP64 exact-payload algebra versus executed FP32 read | 3.46e-7 |
| Independent actual-residual sum versus FP32 read | 3.58e-7 |
| Query insertion + erasure versus measured read change | 3.84e-7 |

These are below the predeclared 2e-5 bound; tolerances were not loosened. FP64
algebra on captured FP32 values can differ slightly from the sequence of rounded
FP32 operations. [Verification receipt](evidence/run-20261206/VERIFICATION.json).

An independent reviewer also used explicit dense forward operators on 192 saved
requests. Read reconstruction error was at most 2.66e-7; independently derived
selected coefficients agreed within 2.22e-16. That calculation does not reuse the
backward recurrence as its reference. [Independent result review](INDEPENDENT_RESULT_REVIEW.md).

## 2. Separating interference, query effects and decoding

### Interference is large and causally consequential

The decomposition separates the requested record's contribution, the other
requested record's contribution, all unrelated source records, and the query.
Mean vector norms across all validation views are:

| Quantity | 8 records | 16 records |
|---|---:|---:|
| Selected source contribution | 1.033 | 0.968 |
| Unrelated-record contribution | 0.516 | 0.787 |
| Query insertion | 0.067 | 0.066 |
| Query erasure of prior memory | 0.029 | 0.039 |
| Net query-write effect | 0.069 | 0.070 |
| Mean unrelated/selected norm ratio | 0.516 | 0.853 |

Vector norms do not add linearly, so insertion and erasure norms must not be summed
to infer the net effect. [Detailed distributions](evidence/run-20261206/TRANSFER_SUMMARY.json).

For sixteen-record answers that are wrong, the mean unrelated/selected norm ratio
is **1.146**, compared with **0.789** for correct answers. The clean-payload cosine
is **0.428** for wrong answers and **0.772** for correct ones. These associations
support the diagnosis, but the stronger evidence is the intervention: subtracting
only unrelated source contributions rescues **443 of the 447 failing native
families**, without breaking any of the 321 originally correct ones.

The native support diagnostic remains very accurate: 7,675/7,680 role positions at
eight records and 7,674/7,680 at sixteen across all validation views. It is not exactly
100% on these new panels. Correct address ranking therefore does not certify faithful
transport of the stored payload through later writes.

The selected coefficient averages 0.387 at eight records and 0.362 at sixteen.
The selected-only oracle retains those actual coefficients and still succeeds on
767/768 sixteen-record families. Thus amplitude attenuation alone is not the main
explanation in these checkpoints; other payloads mixed into the read matter greatly.

![Measured contribution norms](figures/transfer_norms.png)

### Query-write effects are isolated correctly

For the last query write and the same read r:

```text
query effect = beta_q (r^T k_q) [v_q - M_prefix^T k_q]
             = insertion + erasure
```

The direct query-payload term is only the insertion. A query can also erase part
of existing memory. Both are implemented and measured.

The previous 022 no-query-write control skipped the recurrent update as well as
the matrix update. This continuation includes a cleaner matrix-only arm: it keeps
the original query-updated recurrent state, read vectors, combination gate and
decoder, replacing only the message with the read of the prefix matrix. It obtains
314/768 sixteen-record strict families versus native 321/768. The older full skip
obtains 296/768. Neither establishes a repair for the main failure.

This does not show that read-only queries can never be useful after retraining.
It shows that removing the query matrix write from these fitted models is not the
main missing operation. Net query effect is much smaller than unrelated payload
contamination, and deleting it does not yield a consistent gain.

### The decoder can read intact payloads

Substituting clean selected payloads into the **unchanged nonlinear decoder** gives
768/768 strict families at both lengths. A separate linear probe fit only on TRAIN
source payloads also reaches 768/768 when applied to clean selected validation
payloads. Applied to actual native messages, the same probe reaches only 392/768
at eight records and 215/768 at sixteen; that distribution-shift probe is diagnostic,
not a competitive replacement model.

These results show that the payload encoding and original decoder contain a working
value representation for these data. They do not prove all information in a noisy
native message is irrecoverable. A stronger decoder or retraining on longer histories
could still help. The current final-layer repair experiment tests only one limited
class of downstream corrections.

## 3. Protected forward-only repairs

The implementation edits only the copied final `read.weight` and `read.bias`:
528 scalar parameters. Every feature, query encoder, memory update and backbone
weight stays frozen. Native and matrix-only feature paths are evaluated separately.

For input rows X, desired logit residuals R and protected directions Q, the solver
uses an orthonormal complement N and computes:

```text
C = solve(N^T X^T X N + lambda I, N^T X^T R)
deltaW = C^T N^T
deltaW Q = 0
```

The objective is a **sum** of squared residuals plus lambda times squared update
norm. A constant feature covers the bias. Solving uses FP64; final weights are added
and cast to FP32 exactly as in the operational model. Positive regularization,
redundant protection, rank-deficient inputs and full-rank protection are tested
against independent least-squares/KKT references. Full-rank protection permits only
a zero update.

Each seed fits on 2,048 eight-record TRAIN families, all five views: 10,240 request
rows per feature path. Three ridge strengths and four update multipliers are fixed
in [PROTOCOL.md](PROTOCOL.md). Selection uses separate 8/16-record calibration
families. All three seeds' settings and update hashes were sealed **before any
validation or retention input was generated**.

Partial protection uses 16 correctly answered TRAIN anchor feature vectors, rank 16
in the 33-dimensional augmented space. It preserves those specific feature directions.
The full-anchor control has rank 32; its one remaining near-null direction reflects
the final LayerNorm's affine dependence and produces no useful prediction change.

All protection receipts pass. Selected partial-protection anchor logits change by
at most **3.81e-6** after FP32 weight installation; including full-span controls the
maximum is **4.77e-6**. However, protected native O4 breaks **16 of 650** previously
correct eight-record retention families and **19 of 350** previously correct
sixteen-record retention families. Gains elsewhere can hide those losses in a net
score. Local linear protection is not global capability retention.

## 4. Which repairs justify larger-scale training?

The prospective gate required at least a **five-percentage-point sixteen-record
validation improvement in every seed**, without more than a one-point eight-record
regression on validation or retention. None of the four selected repairs passes.
The machine-readable per-seed decisions are in [ANALYSIS.json](evidence/ANALYSIS.json).

| Candidate or mechanism | Decision supported by this study |
|---|---|
| Unprotected final-head O4 | Retain as a cheap diagnostic/control. Eight-record gains are real on these panels; the sixteen-record gain is small and inconsistent. Do not scale it as a solved memory repair. |
| Protected final-head O4 | Keep the tested solver. Do not promote these fitted corrections: all three seeds regress at sixteen records despite valid anchor protection. |
| Matrix-only query-write suppression | Keep as an ablation. It does not rescue the fitted model and does not warrant a standalone scale-up claim. |
| Learned payload isolation / better address geometry | Highest-priority **controlled training experiment**. The oracle subtraction shows what improving transport could recover. A learned, non-oracle implementation remains to be demonstrated. |
| Capacity or interference-aware memory updates | Include in the same matched study: unrelated contamination grows sharply with record load. Distinguish extra capacity from improvements at the same 640-byte state. |
| Decoder retraining on noisy/longer-history reads | Necessary competing explanation/control. The negative linear-head result does not rule out a stronger learned decoder. |

A justified next experiment should compare a learned address/payload-isolation arm,
an interference-aware or capacity arm, a decoder-only retraining arm, and unchanged
COG/delta/GRU/attention under the same exposure and seeds. Keep a fixed-identity
orthogonal-address construction as an engineering ceiling, not evidence that open
language has learned addressing. Use the implemented transfer coefficients to
check whether the learned arm actually reduces unrelated contributions.

Only after a learned non-oracle arm reliably improves strict counterfactual accuracy
while retaining unrelated behavior should expensive architecture-scale training be
prioritized. This run motivates that mechanism study; it does not qualify a large
model, real-language transfer, long agentic sessions or a public release. Gradient
fine-tuning and matched backbone retraining were not executed here.

## 5. Measured CPU request costs and state

One thread, batch one, AMD EPYC 9V74, PyTorch 2.10.0+cpu. Eight warmups and 40
randomized paired rounds per arm/record count/seed. Values below are the arithmetic
means of the three seed medians; all raw samples, prefill/query components, p95,
serialization/restoration times and execution orders are preserved.

| Operational arm | 8-record whole request | 16-record whole request |
|---|---:|---:|
| Native COG | 1.577 ms | 2.383 ms |
| Native O4 | 1.497 ms | 2.418 ms |
| Native protected O4 | 1.494 ms | 2.383 ms |
| Matrix-only query skip | 1.529 ms | 2.364 ms |
| Matrix-only O4 | 1.518 ms | 2.289 ms |
| Matrix-only protected O4 | 1.493 ms | 2.343 ms |
| Unchanged attention | 0.497 ms | 0.508 ms |

COG's prefix state remains **640 logical/backing bytes** at both record counts.
Attention uses 640 bytes at eight and 1,280 bytes at sixteen. Model weights and
offline diagnostic traces are not included in those prefix-state counts.

The small differences between COG repair arms do not establish acceleration.
The head shape is unchanged, and the matrix-only diagnostic still executes the
original query step before discarding its matrix update. These are compound
packed-record requests, not language-model token decoding, GPU measurements or
energy measurements. [CPU summary](evidence/CPU_BENCHMARKS_SUMMARY.json).

## 6. Verification and provenance

- Original source revision: `30c78e181d5de60c13d2c7fa3d92ef2beab8993a`.
- PR-162 base revision: `03c0bd06b9f866d5967905f51b98fcec5dbd9da1`.
- Original checkpoint archive: 27,503,006 bytes, 27 parts, 214 members; all sizes,
  SHA-256 hashes and ZIP CRC verified before loading.
- Original archive SHA-256:
  `ad322ec2abc9d01f08f5a1153456684406bfaf622d659b93e12beb02f53396d1`.
- Original COG and matched-attention terminal checkpoints: three seeds each;
  weights-only loading and strict tensor correspondence.
- Historical development results reproduced: 329/384 strict at eight records and
  184/384 at sixteen, with the original base support/value counts.
- Core algebra, ridge and operational adapter: **25/25 unit tests passed**.
- Independent result audit: **974 checks passed**, rescoring 291,840 ordered-pair
  prediction rows and regenerating only the existing TRAIN/DEV input tapes.
- Installed repair replay: **138,240 answer positions**, 270 forward batches,
  **zero prediction differences**; cached-feature versus operational logits differ by 0.0.
- State/checkpoint round trips and restored continuation: **42/42 panels passed**,
  with exact outputs/states on this host.
- Main diagnosis/fitting run: 12.57 seconds. Separate replay/benchmark: 24.87 seconds.
  These exclude environment setup, implementation, review and packaging.

The benchmark runner's first attempt stopped before timing due to tuple-versus-list
comparison of identical family IDs. Only that harness comparison was corrected.
Its initial source, failure receipt and log are preserved; no scientific repair or
model selection changed. No failed repair candidate or original result was removed.

The original TEST namespaces remain guarded against generation/evaluation. The
new validation uses familiar training pair/layout domains with disjoint families.
Sixteen-record calibration informed selection, so this is fresh-family length-shift
validation, not completely unseen-length extrapolation or a protected-test result.

## Reproduce

Start with a checkout of this review branch containing the original 021/022 sources
and their preserved archive. No GitHub authentication, GPU or paid service is needed
to read the public sources or run these diagnostics.

```bash
git clone --depth 1 --filter=blob:none --sparse \
  --branch research/cog-exact-payload-transfer-023 \
  https://github.com/FPC-effortless/cdl-attention-experiment.git
cd cdl-attention-experiment
git sparse-checkout set research/cog-query-supervision-021 \
  research/cog-query-binding-022 research/cog-exact-payload-transfer-023
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5
python research/cog-exact-payload-transfer-023/restore_evidence.py
python -m unittest discover -s research/cog-exact-payload-transfer-023 -p 'test_*.py' -v
python research/cog-exact-payload-transfer-023/review_results.py \
  research/cog-exact-payload-transfer-023/evidence/run-20261206
```

To rerun the complete diagnostic, use a **new empty output directory**:

```bash
python research/cog-exact-payload-transfer-023/run_diagnostic.py \
  --out /tmp/cog-exact-payload-023-replay
```

`analyze_results.py` and `make_figures.py` operate on the preserved
`evidence/run-20261206` panel. To repeat operational replay and timing while retaining
the existing timing evidence, give the benchmark runner a fresh destination:

```bash
python research/cog-exact-payload-transfer-023/run_benchmarks.py \
  --out /tmp/cog-exact-payload-023-new-cpu-benchmark.json
```

The benchmark refuses to overwrite existing results. It replays frozen settings
only; it never refits. Matplotlib is required only for
rendering the optional figures. The mathematical and neural diagnostics need Torch
and NumPy; the evidence restorer uses the Python standard library.

The full raw outcomes, transfer rows, trace tensors, repair tensors, execution logs,
source snapshot and receipts are preserved byte-for-byte in the multipart evidence
ZIP. Small summaries remain directly readable in GitHub. The restorer validates all
part/member hashes and refuses to replace differing existing files.

## Files to inspect first

| File | Purpose |
|---|---|
| [PROTOCOL.md](PROTOCOL.md) | Prospective splits, candidate grid, tolerances and promotion gate |
| [payload_transfer.py](payload_transfer.py) | Exact attribution, residual reconstruction and frozen decoder substitutions |
| [protected_ridge.py](protected_ridge.py) | Constrained forward-only solve and rank/protection diagnostics |
| [repair_model.py](repair_model.py) | Deployable input-only adapter for the assessed repairs |
| [run_diagnostic.py](run_diagnostic.py) | Source/checkpoint custody, fit/calibration seal and validation |
| [INDEPENDENT_RESULT_REVIEW.md](INDEPENDENT_RESULT_REVIEW.md) | Independent mathematical and outcome audit |
| [ANALYSIS.json](evidence/ANALYSIS.json) | All pooled/per-seed outcomes, paired intervals, and failed promotion decisions |
| [SELECTION_SEAL.json](evidence/run-20261206/SELECTION_SEAL.json) | Exact selected settings and update hashes before validation |
| [CPU_BENCHMARKS_SUMMARY.json](evidence/CPU_BENCHMARKS_SUMMARY.json) | Measured costs and restore checks |
| [Archive manifest](evidence/archive-parts/MANIFEST.json) | Complete recoverable evidence identity and member inventory |

**Disposition:** `EXACT_TRANSFER_VERIFIED; INTERFERENCE_DIAGNOSED; PROTECTED_HEAD_SCALE_GATE_FAILED`.
