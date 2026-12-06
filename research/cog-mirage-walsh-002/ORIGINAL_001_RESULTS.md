# Original COG-MIRAGE-WALSH-001 screening results

Terminal snapshot: 2026-12-06T16:40:53.640Z. **All 15 original CPU screening fits completed successfully.** This campaign is separate from the corrected and augmented 002 campaign. Earlier 5-fit, 11-fit and 14-fit snapshots remain explicit in the machine-readable evidence.

## Source and exposure

[PR #167](https://github.com/FPC-effortless/cdl-attention-experiment/pull/167), training source `b9d7b907680e57532db0bbe906015d4c9f150cf2`; [successful Actions run 47670802941](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/47670802941).

The run metadata and every recovered successful checkout log identify this exact source. Each fit used **1,024 updates × 4 examples × 512 target bytes = 2,097,152 prediction targets**, with seeds 17, 29 and 43. All 15 training commands pin WikiText-103 to revision `b08601e04326c79dfdd32d625aee71d232d685c3`. The sample-start SHA-256 hashes match across all five arms within each of the three seeds. All 15 artifact IDs and GitHub-reported digests are captured.

## Quality results

Lower validation bits per byte (BPB) is better. The ± values are sample standard deviations across the three seeds, not confidence intervals.

| Arm | Seed 17 | Seed 29 | Seed 43 | Mean ± sample SD |
|---|---:|---:|---:|---:|
| Native HH | 2.665991 | 2.656058 | 2.647711 | **2.656587 ± 0.009152** |
| Walsh | 3.039289 | 3.017451 | 3.028810 | **3.028516 ± 0.010922** |
| Band | 3.016830 | 3.039183 | 3.038435 | **3.031483 ± 0.012695** |
| Dense-small, original initialization | 3.050300 | 3.033378 | 3.036690 | **3.040123 ± 0.008968** |
| Transformer A0 | 2.949747 | 2.959220 | 2.920332 | **2.943099 ± 0.020278** |

Every recovered best checkpoint is at update 1,024. Walsh's mean BPB is **14.0003% above native**; band's is **14.1119% above native**. A0 is **10.7850% above native** at this exposure, and Walsh is **2.9023% above A0**.

This screening budget therefore does **not** establish preservation of native language quality under the mixer reduction. The results concern short, matched-exposure byte-language training; they do not establish the outcome after the full planned 100,663,296 targets per fit, or general intelligence and agentic memory performance.

They also do not establish quality at equal compute. A model with greater measured throughput could process more examples within the same hardware-time budget and close or reverse a matched-exposure gap. The separate hosted-runner timings below cannot prove such a crossover. The [new equal-training-time pilot](EQUAL_COMPUTE_PROTOCOL.md) is the prospective test of that question under a common device and declared schedule.

## Does the Walsh transform help?

Walsh-minus-band paired BPB differences are **+0.022459, −0.021732 and −0.009626** for seeds 17, 29 and 43. Walsh wins two of three pairs, with mean difference **−0.002966 BPB** and paired sample SD **0.022836 BPB**. Its mean advantage is **0.0979%**, with mixed direction across seeds. These results do not establish a reliable Walsh-specific benefit. The nominal paired 95% Student t interval (2 degrees of freedom) is **[−0.059694, +0.053761] BPB**, which includes zero. This interval assumes normally distributed seed-pair differences, an assumption that cannot be assessed with only three pairs; it has no multiplicity adjustment.

The original dense-small control has mean BPB **3.040123**, but uses a different initialization variance and bias policy, identified by the independent engineering audit. Its results must remain labeled with that limitation. The 002 implementation corrects this policy and changes component RNG construction; do not pool its results with these fits.

## Cost and evidence limits

Mean training-loop times are native **204.283 s**, Walsh **146.159 s**, band **149.077 s**, original dense-small **108.779 s**, and A0 **155.906 s**. These exclude validation and checkpointing and come from separate hosted runners. They are descriptive run measurements, not controlled hardware speedup or energy evidence.

The JSON preserves each final training record, latency samples, sample hashes, job/log links and artifact IDs/digests. Artifact digests are GitHub-provided metadata; artifact bytes and checkpoints have not been independently downloaded or replayed during this recovery. **Original 001 loaded, materialized and hashed TEST**, even though its recovered commands did not enable TEST scoring and no TEST score is present. It must not be described as having untouched TEST data. The corrected 002 loader retrieves only train and validation shards. Full raw logs are not duplicated in the evidence; the extracted terminal records retain their verification URLs.

## Earlier execution failure, diagnosed in one job

Earlier run [47668415954](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/47668415954) failed all 15 training jobs. The [native seed-17 failed log](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/47668415954/job/146141691104) confirms a dependency incompatibility before training: `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4`. The operator checks had passed before the dataset import failed. This is not architecture-quality evidence. The remaining 14 failed jobs retain metadata-only cause status; their logs were not individually audited.

## Separate 002 CI: dependency error resolved

At source `392761569f2fde295ee97450d698399a0465e008`, ordinary CI and both “COG Walsh 002 numerical and recovery checks” workflows passed. The [verified engineering job](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/47673628226/job/146158258562) shows its numerical/recovery step completed successfully.

The prior source `b5bd460557a90f577e7da2d42071e74a27303d14` failed one data-isolation test because `huggingface_hub` was missing in the CI environment. That historical failure remains in the JSON; the CI-only dependency fix resolves it on the exact later commit.

Machine-readable source: [original_001_screen.json](evidence/original_001_screen.json).
