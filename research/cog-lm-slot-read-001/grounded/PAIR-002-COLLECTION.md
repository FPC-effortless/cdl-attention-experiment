# COG-GROUND-PAIR-002: completed notebook run, partial evidence recovery

**Do not promote this patch.** The evidence-sensitive candidate reported 0 of 192 exact answers on the fixed SQuAD development panel, below the predeclared 48/192 gate. It also reported 0 exact with the question alone and 0 with the unrelated-evidence control. This result is a verified observation of notebook output, not an independent replay from recovered checkpoints.

The native COG continued from the exact existing native state, with output vocabulary and decoding unchanged. Both arms used the same batches and optimizer schedule (240 updates x 4 real questions per arm); the additional training loss distinguished correct from unrelated, length-matched context in one arm. See [pinned paired runner](https://github.com/FPC-effortless/cdl-attention-experiment/blob/22467dfef9553fd729bb813a09f3701c49d79e5b/research/cog-lm-slot-read-001/grounded/run_paired_ground.py). The export cell requires a successful exit and both arm receipts before presenting exports. It had reported both weight checksums before the runtime was reclaimed.

| Reported candidate condition | Exact / 192 | Token F1 |
|---|---:|---:|
| Correct paragraph | 0 | 0.72% |
| Question only | 0 | 0.95% |
| Unrelated paragraph | 0 | 1.02% |

The notebook reported teacher-forced reference answer content at 2.928957 bits/byte with the correct text vs 2.944057 bits/byte with length-matched wrong text. That 0.015099-bit advantage over the wrong text is not correct generation. Without recovering the matched control receipt, it is not evidence the training change increased the advantage.

## Recovery boundary

The notebook showed final step 240 for the candidate, its completed scoring, and the paired completion marker. The receipt bundle and both weight checksums were displayed. The fresh sandbox no longer exposed the log, exit file, or either scored receipt. The resulting bytes were not recovered; a hash is not an archive. The matched control's scores are not verified and are not reported. No training was restarted during collection.

- Receipt bundle SHA-256 recorded in MoLab: `ce0fd0901fe5c354552b5472ff8116c3fd7644db9afc30e24a7503cb10a219a6`.
- Matched CE weight SHA-256 recorded in MoLab: `3d888b629bc74e783d633ba639391beb33b5c170a758bb12e8b1fca3614df9a5`.
- Evidence-margin weight SHA-256 recorded in MoLab: `0844e65afc7287dea53acb523623c1190eb2076663049972f0f90ffb4e6ac1a0`.
- No official test result, long-memory result, deployment speed claim, or separated matched effect.
