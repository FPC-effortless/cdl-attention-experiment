# CMT-002 — trainable Transformer engineering admission
Date: 18 December 2026. Private, isolated continuation of CMT-001. No other experimental branch or checkpoint is modified. Research index base: https://github.com/FPC-effortless/woyengi-research-evidence/blob/99fa91ce5be605c9787780c216aa9a30d3bd4172/JOINT_EVIDENCE_INDEX.json (PR11; source of original design).
 
## Hypothesis / falsifier
The CMT-001 two-pole interval attention can be differentiated and streamed through an ordinary Transformer without introducing future information, nonfinite gradients on zero variance, extraneous persistent tensors, or incorrect restart. Reject engineering admission if any preregistered check fails. This does not establish learned memory, successful generation, quality, throughput, or 256K positions.

CMT uses a single softmax over exact recent and virtual historical K/V pairs. Each disjoint historical cell stores count, interval, key/value means, variance of projection onto a fixed seeded per-head direction and key/value covariance along that direction. Merge adjacent cells by centered parallel population formulas; smallest combined population, oldest ties. Two attention poles represent the centered covariance; each has log(n/2) additive mass. Degenerate variance below 1e-12 reduces to duplicate means; clamp before square root. No COG, FACPA, Nexus, FLOCK, CED, LRC or converted weights. Config: 12 layers, width384, 6 query/2 KV heads, width896 SwiGLU, RMSNorm, RoPE, byte vocab256, tied embedding, 17,212,800 parameters; 64-position blocks, 8 raw blocks (peak 512), 128 cells. Context positions are bytes, not BPE tokens. Contrasts FP32 or float64 oracle, raw KV projected dtype. Full, sliding local, equal-schedule and equal-byte centroid modes are supported with identical weight tensors. Fixed axis buffers are not counted as trainable parameters.

## Bounded preflight
CPU only, Python 3.12, PyTorch 2.6.0 CPU (pinned). One GitHub-hosted job, timeout 10 minutes, two CPU threads and no GPU or expensive model workflow. Tests:
1. Pooled moments vs direct FP64, exact two-key/value pole reconstruction and oracle attention.
2. PyTorch gradcheck, zero and near-zero variance finite backward.
3. Same-parameter full attention forward and gradient parity before compression.
4. Arbitrary chunk partition vs canonical schedule including coarsening, gradient parity, prefix causality.
5. Model/architecture-bound serialized carry, bitwise same-order restoration, reject incompatible mode/bad cursor.
6. Exact CPU AdamW update/model/optimizer/loss after save and resume, illustrative tensor fixture only.
7. Repeated actual state backing accounting for contrast/mean/local, finite cap and complete partition.
8. 32K-position FP32 merge statistics vs direct FP64 on independent numerical fixtures, fixed tolerance.
9. Actual 17.21M model, one optimizer update, initialized weights and illustrative byte string 576 positions (includes first compression); finite gradients all parameters. This is an engineering smoke, not a dataset benchmark.
Failure logs retained. Run `python test_preflight.py`. JSON receipt prints each pass and writes final only on all success. Do not infer a scientific fit from the one update. No GPU job until engineering receipt, data admission, provider quota and canonical lab owner/council reconciliation.

## Next prospective scientific study
Use screened/pinned WikiText-103 real corpus, document-separated input, identical per-seed tapes, 2048 positions, seed17 before seeds29/43, equal parameter architecture with full GQA (same shape); same-size local cache and centroid ablations. CMT vs equal-budget mean and full GQA primary three-arm calibration; local and same-schedule mean before promotion. At default raw BF16 and summary FP32, logical max ~6.047 MiB, not device memory. Strong centroid budget requires 254 cells vs CMT128 because of metadata and FP32 covariance; exact measured allocations must determine final count. Equal time and equal target bytes are distinct analyses. Exact target caps 1M/5M/10M/25M, data order and optimizer step numbers recorded, stop and resume with model, optimizer, RNG, scheduler and source+tape identities. If local GQA fails nearby/oracle positive control on real Quoref/SQuAD, calibrate training before interpreting distant evidence. Preserve raw predictions restricted to private storage. No quality claims from engineering receipt.
