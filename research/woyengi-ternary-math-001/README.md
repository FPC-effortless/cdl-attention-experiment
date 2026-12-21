# WOYENGI-TERNARY-MATH-001 — Native COG pilot

Status: **engineering pilot queued; not a scientific promotion**.

This branch tests a specific claim from the WTAP proposal: can a selected set of COG's static feed-forward matrices learn with ternary weights and no full-precision master matrix, while keeping COG's carried memory state in FP32?

## What is being run

The pilot uses the actual Native COG HH and U model adapters from research/woyengi-train-001/vendor/cog009.py and models.py. It trains on the public WikiText-2 raw train split using byte-level UTF-8 input (256-symbol vocabulary). The validation split is used only for the declared validation metrics. The WikiText test split is not loaded.

Four matched arms per architecture and seed:

1. fp32: full-precision COG with AdamW.
2. ternary_ste: ternary forward weights with a full-precision latent master matrix and AdamW (BitNet-style STE control).
3. wtap_hold: ternary FF weights with no full-precision master matrix; dense FP32 sigma-delta evidence, factored row/column second moments, and blocked outward evidence retained at saturation.
4. wtap_project: same masterless method, but evidence pointing outward at a saturated trit is projected away. This isolates one unresolved boundary-policy choice.

Only the FF matrices under each COG block's ff module are ternarized. Their per-output-row scales and biases remain trainable real-valued auxiliaries. All remaining model weights are trained by AdamW. COG recurrent, local, and carried memory state stays FP32 and is not quantized.

The proposed evidence update is:

- Convert the matrix gradient to trit units using the current row scale.
- Update factored row/column second moments.
- Normalize the gradient with the factored variance estimate.
- Accumulate normalized evidence with leak 1 - 1/128.
- Flip a trit at threshold 16, only when the move is legal.
- Spend threshold from the accumulator for actual flips.

The accumulator is dense FP32, not low-rank. This is deliberately a direct test of the proposed per-weight error-feedback rule, not an implementation of the published TTF optimizer. The hold policy implements the proposal's actual-delta semantics. The project policy tests a distinct saturation correction.

## Fixed pilot protocol

| Setting | Value |
|---|---:|
| Architectures | Native COG HH, Native COG U |
| Methods | 4 |
| Seeds | 9001, 9011 |
| Fits | 16 |
| Updates per fit | 256 |
| Batch | 8 |
| Context | 128 bytes |
| Targets per fit | 262,144 |
| Total training targets | 4,194,304 |
| Evaluation | 96 fixed-seed validation windows per fit |
| Optimizer | AdamW for ordinary parameters; WTAP threshold updates for ternary matrices |
| Device | CPU |
| Checkpoints | Final state dictionaries with SHA-256 receipts |

All methods within a given architecture/seed use identical initial model weights and identical train-window start indices. The seed is the pairing unit. Training order is deterministic. No official TEST split is accessed.

## Memory-specific measurements

For each fit the runner records:

- held-out byte loss and byte accuracy;
- trit occupancy, flip fraction, blocked-at-boundary fraction and residual magnitude;
- optimizer-state payload estimates for the selected FF matrices;
- the carried-state dtype, size, norm and finiteness;
- maximum logit/state discrepancy between a full 1,024-byte sequence and the same sequence processed in two carried chunks;
- cosine and relative L2 distance of the final carried state against the FP32-trained model for the same architecture and seed.

These continuation checks test state hand-off consistency. They do not by themselves establish long-horizon semantic recall or agent-task success.

## Important distinctions

- This is a real training pilot on public text, not a synthetic gradient-only demonstration.
- It is a CPU run. No GPU throughput, kernel speedup, energy, or peak-VRAM claim is made.
- Training trits are stored in expanded int8 form. A 5-trits-per-byte packing size is reported only as a theoretical payload estimate; no packed training/inference kernel is implemented here.
- The dense residual is FP32 and therefore does not realize TTF's low-rank accumulator memory profile.
- The TTF paper/code are a separate reference method. This pilot is not a bit-for-bit TTF reproduction.
- S3R-EC/backward gradient quantization and Sigma-Delta Sampler reproduction are not included in this first controlled comparison.
- The connected repositories inspected for this work did not expose a canonical WD-1 or FACPA training adapter. Results must be described as Native COG HH/U only, not WD-1/FACPA.
- The result is not a Veritas benchmark qualification or a model promotion. It requires independent review and longer, separately admitted training before any architecture decision.

## Run locally

From this directory, with Python 3.11+, PyTorch 2.5.1+, and NumPy:

    python -m unittest -v test_wtap
    python run_pilot.py

The GitHub Actions workflow runs the tests, trains all 16 fits on CPU, and uploads output/ as a review artifact.

## Decision criteria

Do not select a winner on one seed or loss alone. First verify all 16 receipts, finite losses/gradients, exact exposure, trit-only value support, and FP32 memory-state preservation. Then compare paired validation-BPB deltas against the FP32 and STE controls by architecture and seed. A masterless method is only a candidate for a larger campaign if it learns materially better than an undertrained/discrete baseline without unacceptable state drift or pathological trit saturation.
