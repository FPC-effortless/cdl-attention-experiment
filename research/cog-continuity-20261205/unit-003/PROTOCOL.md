# COG-UNIT-003: confidence-gated two-peer routing

This stays on the independent computational unit branch. No changes to COG-CORE
or NanoCOG. UNIT-002 GPU notebook (hosted copy in the private archive):
the same dense-trained model scored 78.9% on near-collision families when
hardened and 75.9% when blended, while exact matching restored 100%. Therefore
the fallback is a hypothesis, not inherently safer than hard routing. A valid
result may favor matching geometry rather than enabling fallback.

The [joint GitHub results index](https://github.com/FPC-effortless/cdl-attention-experiment/blob/85ff5e86b179dc1d0e228c0ee5e74d7eee0b63dd/research/nanocog-001/RESULTS_INDEX.md)
records PULSE-006 current-event routing and BIND-SYN-001 supervised writes.
Neither is a comparison of this same-model, two-peer communication fallback.
The repo query for PRs containing both “fallback” and “routing” produced no
matching result; that is not a claim the mechanism is novel.

## Mathematical result, measured without training

When query and candidate are identical, a shared nonzero projection followed
by normalization makes their cosine exactly 1 in real arithmetic. A distinct
candidate has lower cosine unless its projected vector is a positive multiple
of the query projection. Thus rank reduction need not lose exact identity of a
finite codebook; simply retaining five raw coordinates can lose it.

The preflight enumerated all 32,512 ordered distinct same-parity pairs in the
eight-bit space (7,168 differ by exactly two bits). One fixed, randomly sampled
shared rank-five projection had zero ties or reversals for exact cues, also
after rounding the projected vectors to BF16 or per-vector INT8 storage and
computing cosine in FP64. Taking only five coordinates created 768 exact ties,
all included among the two-bit distractors. Minimum rank-five FP64 cosine gap:
0.0277153. This is an exact-cue, finite-set test using untrained weights, not
evidence about learned accuracy, approximate cue robustness, low-precision
arithmetic or downstream language representations.

Negative control: halfway between two advertisements, moving either of the two
possible queries to the midpoint produces the identical observation. The two
root-switch views have different required answers, so observing both payloads
cannot solve both in that situation. The GPU diagnostic instead moves cues only
35% toward the competitor, where deterministic full-space dot product is
still correct. This stresses small margins without requiring impossible inference.

## GPU experiment, not yet run

Nine fits: untied rank five (3,810 parameters), tied normalized rank five
(3,693), and tied normalized rank eight (3,765); three paired seeds and the
same 480 updates x 32 five-view families. Matched backbone and data, but the
two tied scorers have fewer parameters. Tying and normalization are one design
change here; rank five versus rank eight isolates width within the tied design.
Train on even-parity tags; calibrate on two fixed odd-parity validation panels
with 256 families each. Evaluate on distinct seed-generated odd-parity panels
with 768 families per condition, including two-bit distractors and softened
cues. Exact rank-one choices, always mixing both peers, confidence fallback,
and parameter-free raw-code matching are compared on each trained model
without changing its message weights or readout. Training supplies only answer
labels; generated target paths are used by diagnostics, never by model input.

Thresholds are quantiles of validation margins plus the always-hard endpoint.
To qualify on validation require at least 90% strict five-view family accuracy
on both clean panels and at most 35% second payloads on either. Among eligible
thresholds choose the lowest worst-panel second-payload fraction. If no
threshold qualifies, report the best worst-panel accuracy and mark it failed.
Freeze thresholds before examining test results. A GPU fallback is worth
retaining only if it repeats that accuracy and traffic gate on both held-out
clean panels in all three seeds and beats always-dense measured latency at
batch 64 or 256 without a material batch-one regression. Report the stress
panel separately. Report hard route accuracy and true-path inclusion
separately; inclusion does not imply a correct answer.

## Co-design and reproducibility

A compact execution path actually skips second payload reads/transforms for
confident receivers at the tensor algorithm level. A full-compute shadow
reference using the same mask checks every decision and numeric output in
preflight; GPU checks compare logits too. Time dense, hard, compact and shadow
at batch 1/64/256 on identical examples. Report median and 95th percentile
of repeated 16-call averages (not per-request tail latency). Charge the CUDA
compaction/synchronization and scatter to the adaptive path. This is not
a hardware trace; SRAM traffic, chip area and energy remain unmeasured.
Only design a hardware dispatch primitive after establishing a useful
accuracy/work frontier, even if CUDA compaction consumes the software gain.

Run `python fallback.py` for the no-fit preflight. The self-contained
`cog_unit_003_molab.py` requires CUDA to launch; all data are generated in the
notebook, no pretrained weights or external datasets are imported.
