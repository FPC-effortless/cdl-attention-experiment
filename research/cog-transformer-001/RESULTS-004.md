# COG-TRANSFORMER-004 — first fit receipt and next experiment
Source pilot commit 82a19b2ed9126249d8945dd92730bafa85d518b6; stable routing candidate 3d4df0ba476db33ae57b32f5cb6f80b7500f1395.
All three original CPU fits completed: https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/48833732447

## Measured equal-data pilot
FP32, 17M matched parameters, seed 17, 245 updates, batch 2, 4096 byte context, 2,007,040 targets/arm; validation 65,536 sampled target bytes. Same SHA256 corpus across arms: train 75700a8a9b5d4f8eb4713fc4b0dab55fbcf96a4c4371ff999ad59059fcf58e49; validation 82fcd7e597f3aa1c474da5c45c834e35f77479bcd000dc656fc756ac3b4e1338.
| Arm | Parameters | BPB | Byte accuracy | Active training seconds | Bytes/sec | Preflight 4096 state bytes |
|---|---:|---:|---:|---:|---:|---:|
| GQA | 17003208 | 2.9884596714009724 | .398834228515625 | 3584.0241237410023 | 559.9962306908394 | 50331648 |
| Local | 16998893 | 2.5100016149348523 | .5025177001953125 | 1571.9172238149981 | 1276.8102350383128 | 1616672 |
| Assisted hard | 16998989 | 2.5045598903810706 | .502960205078125 | 3010.6710962450034 | 666.6420661171653 | 7939616 |

Distinct CPU runners, so speed ratios are descriptive only, not hardware-matched. State measurements come from one-update preflight, not full-fit profiler. Equal-data loss advantages are 16.01% and 16.19%; assisted improves local loss by ~0.22%, insufficient to attribute gains to archive routing. Local preflight state is 96.79% lower than GQA; assisted 84.23% lower. These are carried tensor bytes, not all runtime memory. This pilot does not establish 95% downstream quality, 5x throughput or exact recall. Original runs saved metrics/config/profile, not downloadable weights.

## Stability
Original real portability 11/12 passes; one Intel two-thread near-tie switches block and causes 0.0040836185 max logit delta; forcing identical IDs reduces to 0.00000190735 diagnostically. https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/48833388900
Candidate continuous cutoff weight: 12/12 candidate checks pass across two runners (six frozen-hard-weight and six candidate-trained); max candidate delta 1.9073486e-6; zero argmax mismatches. Both candidate runners' hard control also passes every cut, so the original failing case was not reproduced under these runner assignments. Do not claim cross-CPU root-cause correction established; exact near-tie engineering regression passes. https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/48834016299

## Frozen next work
- Seed 29: GQA/local/fade-assisted 8M requested target bytes each, GQA+frontend/native/FIFO 2M each. Compare at 245 updates (2,007,040 bytes), and at later matched exposure for main arms. This is a six-fit CPU intermediate campaign, not the full 21-fit GPU program. Seed 17 hard and seed 29 fade results are not a controlled estimate of fade's quality impact. Same-CPU training times are not established by separate runners.
- Real held-out continuation: 16 eligible test documents, fixed seed 420, same 512 target bytes per document, prefix lengths 512/2048/4096/8192, compare with archive cleared before suffix generation in assisted/FIFO. Test split reserved before training; no tuning on test. This is language continuation, not exact QA. Cross-split normalized text/title checks are not exhaustive contamination audits. Heading segmentation may over-split some articles.
- Matched CPU profiling: same runner, interleaved randomized arm order, three timed repeats after warmup, common real input, 512/4096/8192 bytes and 32 supplied-byte decode; one-update weights. Compare state, prefill and decode, not trained downstream quality.
- Extended run: https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/48912780921
- Matched benchmark and prior profile extraction: https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/48912861107

No GPU execution access in this session; no full GPU campaign, production model claim, deployment or merge. Public repository; trained checkpoint files are not included in published workflow artifacts pending a private persistence route.
