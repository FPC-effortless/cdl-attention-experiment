# Independent result review — COG-EXACT-PAYLOAD-023

Reviewed 6 December 2026. **PASS for artifact integrity, metric arithmetic,
selection isolation, existing input-tape reproduction, and saved-trace
reconstruction. No tested deployable repair passes the prospective scale gate.**

This is an independent internal agent review. It is not external replication,
a second training experiment, or evidence of real-language capability. The
review does not fit models, choose new settings, generate new panels, or
access protected TEST. Operational cloned-model replay and timing are separate
records produced by the main execution workstream.

## Reproduce the review

From the repository root:

```bash
python research/cog-exact-payload-transfer-023/review_results.py \
  research/cog-exact-payload-transfer-023/evidence/run-20261206
```

`review_results.py` was added after the frozen diagnostic run. It produces
`evidence/run-20261206/INDEPENDENT_RESULT_REVIEW.json`, including its own hash,
reviewed artifact hashes, and the complete list of **974 passing checks**.
Every file listed in the original run's source manifest still matched its
recorded hash during this review.

The reviewer independently regenerated only the already recorded TRAIN/DEV
input tapes, checked actual-input and family disjointness, recomputed
**291,840 ordered-pair prediction rows** from saved predictions and targets,
recomputed all retention transitions and calibration selections, checked
saved repair-file/tensor hashes, and reconstructed the illustrative trace
messages using explicit dense forward operators rather than the production
diagnostic's backward coefficient algorithm.

## Custody and selection checks

- The run's original archive identity remains
  `ad322ec2abc9d01f08f5a1153456684406bfaf622d659b93e12beb02f53396d1`.
  The execution receipt records 27 verified parts and 214 verified members.
- The source maps at run start and selection seal agree, and the seal's
  SHA-256 matches the verification receipt.
- All three original seeds have sealed selections. The input audit captured
  at selection includes only historical replay, fit, anchors, and calibration.
  It contains no validation or retention panel.
- Every one of the 144 calibration candidate records is retained. The
  prescribed strict-family / ordered-pair / smaller-alpha / larger-gamma
  ordering reproduces every selected setting.
- Recreated input digests, row counts, and within-view duplicate counts match
  the stored tapes. Actual inputs and family IDs do not overlap between
  panel namespaces. Paired attention reuses the same evaluation inputs.
- The data guard permits only TRAIN and DEV. The review similarly rejects
  any other split. Protected TEST was not generated or evaluated.

Historical native strict-family counts reproduce **329/384 at eight records**
and **184/384 at sixteen records**. These remain historical development
results; the fresh validation panels below contain 768 families per length.

## Fresh validation outcomes

Each family requires both ordered answers to be correct in all five views.
Denominators are 768 families: 256 for each of the three checkpoint seeds.

| Arm | Eight-record strict | Sixteen-record strict | Interpretation |
|---|---:|---:|---|
| Unchanged native COG | 640/768 (83.33%) | 321/768 (41.80%) | Reference |
| Matrix-only no query write | 648/768 (84.38%) | 314/768 (40.89%) | Does not resolve the load failure |
| Historical full query-step skip | 637/768 (82.94%) | 296/768 (38.54%) | Changes recurrent state as well |
| Native O4 output-head repair | 656/768 (85.42%) | 325/768 (42.32%) | Small, seed-dependent changes |
| Protected native O4 | 637/768 (82.94%) | 310/768 (40.36%) | Numerically protected anchors; worse validation |
| Matrix-only O4 | 661/768 (86.07%) | 324/768 (42.19%) | Small, seed-dependent changes |
| Protected matrix-only O4 | 646/768 (84.11%) | 311/768 (40.49%) | Does not repair the sixteen-record failure |
| Oracle clean payload | 768/768 (100%) | 768/768 (100%) | Nondeployable diagnostic |
| Oracle selected contribution only | 768/768 (100%) | 767/768 (99.87%) | Nondeployable diagnostic |
| Oracle removal of unrelated terms | 768/768 (100%) | 764/768 (99.48%) | Nondeployable diagnostic |
| Unchanged matched attention | 768/768 (100%) | 768/768 (100%) | Competent reference on these panels |

The separately fitted clean-payload linear probe also achieves 768/768 at
both lengths. Applied directly to native messages, that same probe achieves
392/768 and 215/768. This supports clean-payload separability and a transport
problem in this task; the cross-distribution probe result is not a general
proof about all decoders.

The full-anchor-span protected heads produce exactly the same predicted
answers as their respective pre-repair feature-path baselines on both
validation and retention panels. Their effective freedom is too restricted
to yield a useful repair here.

## Separating interference, query write, and decoder behavior

The main run's maximum absolute differences were:

| Check | Maximum absolute difference |
|---|---:|
| Exact-payload reconstruction versus native FP32 message | 3.457142e-7 |
| Independent residual reconstruction versus native message | 3.579090e-7 |
| Query insertion plus erasure versus measured message change | 3.837049e-7 |

All are below the prospectively fixed 2e-5 gate. Traced logits, aggregate
logits, and support scores matched the original computation bitwise in all
150 traced batches. An independent dense forward reconstruction of 192 saved
requests had maximum message error **2.659715e-7**, and its selected transport
coefficients differed from the recorded coefficients by at most
**2.220446e-16**.

Across all validation roles and views, support correctness is **7,675/7,680**
at eight records and **7,674/7,680** at sixteen. It is therefore nearly perfect,
but the new panels must not be described as universally 100% support-correct.

The sixteen-record validation diagnostics show the following mean vector
norms: selected contribution **0.9681**, unrelated-record contribution
**0.7875**, and net query-write effect **0.0698**. The mean ratio of unrelated
to selected contribution norms is **1.1463 for wrong role answers** versus
**0.7892 for correct role answers**. The analogous net-query ratios are
**0.0807** and **0.0739**. These stratified associations are descriptive;
the controlled message interventions provide the stronger causal evidence.

Keeping the actual query/recurrent context and decoder fixed while replacing
the message with the clean selected source payload restores all strict
families. Removing just the unrelated-record contribution restores all but
four sixteen-record families. Removing the matrix query write does not
restore the failure. Together, these results identify prefix payload mixing
and interference as the dominant tested bottleneck. They show that the
unchanged native decoder can answer this domain when given faithful payloads;
they do not establish that the decoder is optimal on noisy messages or that
query writes never matter.

The oracle interventions require gold contributor positions and offline
trace history. Their scores cannot be presented as deployed COG accuracy or
as a repair that preserves the 640-byte inference state.

## Protection is local; unrelated regressions remain

All twelve numerical protection receipts pass. Six 16-anchor constraints
have rank 16 and free dimension 17; six full-anchor-span controls have rank
32 and free dimension 1. Across them, the largest FP64 `deltaW @ Q` residual
is **6.032385e-12**, and the largest measured FP32 anchor-logit change is
**4.768372e-6**. The protocol's fixed rank cutoff and deployment tolerance
were not altered after observing results.

The separate retention panel exposes why these checks do not imply global
preservation. Native COG originally gets 650/768 eight-record families and
350/768 sixteen-record families fully correct. The table counts originally
correct families that become wrong after each repair:

| Repair | Eight-record regressions | Sixteen-record regressions |
|---|---:|---:|
| Native O4 | 6/650 | 12/350 |
| Protected native O4 | 16/650 | 19/350 |
| Matrix-only O4 | 14/650 | 18/350 |
| Protected matrix-only O4 | 14/650 | 25/350 |

Some arms also repair other previously wrong families, so net accuracy can
rise while formerly correct cases regress. For example, native O4 reaches
676/768 and 366/768 on retention, yet still loses the 6 and 12 families above.
Protecting sixteen specific TRAIN feature vectors is not a guarantee about
these unrelated holdout families.

## Larger-scale training decision

The prospective gate requires at least **five percentage points of
sixteen-record validation improvement in every seed**, plus no more than one
point of eight-record regression on validation or retention. All four
selected repair families fail. Their sixteen-record validation gains by
seed 10007 / 10009 / 10037 are:

| Repair | Seed 10007 | Seed 10009 | Seed 10037 |
|---|---:|---:|---:|
| Native O4 | +3.125 pp | -1.172 pp | -0.391 pp |
| Protected native O4 | -3.125 pp | -0.391 pp | -0.781 pp |
| Matrix-only O4 | +3.516 pp | -1.172 pp | -1.172 pp |
| Protected matrix-only O4 | -0.781 pp | -0.781 pp | -2.344 pp |

**Do not promote these output-head patches or a query-write-off patch to
larger-scale training on the strength of this run.** The strongest supported
next mechanism study is improved payload isolation: learned address geometry,
write interference/capacity management, and address/value separation, with
the original decoder and matched attention retained as controls. Oracle
rescue supports investigating those mechanisms; it does not qualify any
particular deployable implementation before it is trained and tested.

Dedicated decoder training remains a useful ablation, but these results do
not support treating decoder fitting alone as the primary remedy. No
gradient fine-tune, real-language transfer, zero/sparse contributor-supervision
training, GPU speedup, energy advantage, or release qualification was measured.
Sixteen-record calibration informed selection, so the validation claim is
fresh-family performance after length-shift calibration, not wholly unseen
length extrapolation.
