# COG-NATIVE-ISOLATION-001 — T4 result

13 December 2026. Diagnostic complete; native execution qualification **FAIL**; full training remains blocked.

The original native failure is reproduced on a Tesla T4 using PyTorch 2.11.0+cu130, the 16,996,100-parameter native model, seed 9301, FP32, batch 4, sequence 2,048, scan chunk 64, and two consecutive WikiText-103 validation batches. No architecture or tolerance was changed. Only the native scalar scan was compiled; AdamW remained eager, `fused=False, foreach=False`.

## Measured results

| Check | Result |
|---|---|
| Independent eager repeat, both updates | Bitwise identical |
| Compiled update failures | 75 parameter tensors on step 1; 1 on step 2 — 76 total |
| Next-byte predictions | Step 1: 8,190/8,192; step 2: 8,192/8,192 |
| Ordinary logits, state, loss, gradient and optimizer-moment gates | Pass original numerical tolerances |
| Identical-gradient AdamW replay | 6,648 exact comparisons, zero failures |
| Eager fresh-process checkpoint next-update replay | 2,043 exact comparisons, zero failures |
| Compiled fresh-process checkpoint next-update replay | 2,043 exact comparisons, zero failures |
| Same-weight/path and different-weight/eager prediction probes after updates | Six panels of 8,192 positions, zero disagreements |
| Initial arms | Three fresh processes, six optimizer steps |
| Main diagnostic campaign wall time | 319.832 seconds, excluding subsequent boundary probes and packaging |
| Full training fits | Zero |

The general gate remains `atol=1e-5, rtol=1e-3`; actual FP64-subtracted parameter changes use `atol=1e-7, rtol=5e-3`; argmax must match at every position. Eager repeat passed before compiler discrepancies were interpreted.

## First divergent operation

The first native scan invocation already differs. Its payload, retention coefficients and incoming state match exactly. Scan output maximum absolute difference is 1.7881393432617188e-7; final state difference is 8.940696716308594e-8.

Separate replays of the real captured operands show exact retention complements and innovation products. The first difference appears in the local affine prefix at batch 0, chunk 0, time 1, feature 14 (pair 7, component 0), at prefix stride 1:

`c1 + a1 * c0`

| Operand/result | Value |
|---|---:|
| a1 | 0.7738021612167358 |
| c0 | -0.12274034321308136 |
| c1 | 0.0993119329214096 |
| Eager observed | 0.004335187375545502 |
| Inductor observed | 0.0043351901695132256 |
| Absolute discrepancy | 2.7939677238464355e-9 |

Exact rational arithmetic, with nearest FP32 and ties-to-even adjudication, reproduces the eager result by rounding the product before addition. Rounding the multiply-add once reproduces the Inductor result. Generated Inductor kernel modules record `enable_fp_fusion=True`.

This is strong evidence of fused multiply-add rounding as the first localized discrepancy. It is not a claim that compiled arithmetic is less accurate: here its error against exact arithmetic is 9.486988972184918e-11, versus eager's 2.6990978341245864e-9. No PTX instruction-level audit was performed. Instrumented boundary probes can affect fusion; the uninstrumented failure was reproduced first, and traced/untraced control outputs matched.

## Backward and optimizer separation

With identical captured inputs and real eager upstream gradients, default Inductor changes payload gradients by at most 3.637978807091713e-12 and retention gradients by 1.4551915228366852e-11. All 58 captured scan/oracle tolerance checks pass, including comparisons with differentiable affine autograd and FP64 references. Whole-scan AOT-eager and the existing precision-cast intervention produce exact captured outputs and gradients. These are single-scan results, not full-model qualification.

Four independent eager AdamW replays establish exact agreement for identical gradients. Substituting compiled gradients reproduces 75 first-step failing parameter tensors, containing 269 failing update elements. The 75 tensors contain zero gradient sign reversals; sign reversal is not required to produce the failures.

Example, `emb.weight[50060]`: gradients 8.352799341082573e-9 (eager) and 7.654307410120964e-9 (compiled) differ by 6.984919309616089e-10. Realized parameter changes are -4.5321881771087646e-5 and -4.316680133342743e-5, a difference of 2.1550804376602173e-6. FP64 idealized updates show the same amplification. AdamW's near-epsilon sensitivity, rather than nondeterministic optimizer execution, explains this replay result. The experiment does not attribute every downstream discrepancy solely to one prefix element.

## Prediction disagreements

| Document line | Target byte offset | Target | Eager argmax | Compiled argmax | Eager top-two margin | Maximum logit perturbation |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 206 | 73 | 165 | 219 | 2.384185791015625e-7 | 1.3113021850585938e-6 |
| 2 | 979 | 99 | 92 | 236 | 9.5367431640625e-7 | 1.2516975402832031e-6 |

Both are near ties before the first optimizer update. Neither satisfies the sufficient stability condition `margin > 2 * maximum_logit_perturbation`. This explains the disagreement but does not waive the exact prediction gate. Full vocabulary logits, document hashes, byte offsets, targets and margins are preserved in the original comparison JSON.

## Source and reproducibility

- Original architecture and preflight source: `5aa6f843b9bf296df78eb5eb9c24b4c755ce4680`.
- Reused STRUCTURE-004 diagnostic source: `ed417d59338e223e6b1c2c6a7a051743f7421bbd`.
- Initial executable isolation source committed before execution: `88ac750268611d0b6bfca0e9684b1bdf036873be`.
- Conditional boundary probe committed before execution: `0d7a17a5fe9496a845660757a71d74f6410e6238`.
- Corpus SHA-256: `002f9dcb30fb812c98673b1d2430ce22203f72239004359d4d8c40a9f4fc37ca`.
- Shared initial serialized state SHA-256: `78a213bf93a2820df2c237e2e8289a55c36e3fd5ff393ed3013d018f0e56afcd`.
- Real scan capture SHA-256: `3dd3dd422fa07b7af55362cf6442daf6004b6566353fc4bd41d016173f730ca6`.
- Original compact GPU reports ZIP: `99b359071ba0a3bb8f047d0599a052bd767665afeadafbd8438dc58ff1fb47e4`, 461,742 bytes, 54 members.
- Original raw scan captures ZIP: `e2ff5e53b97f43fdf5f146ad86b25e5ce2cac4ee7c3a8648a74a87f5c361bfcc`, 59,883,785 bytes, 4 members.

Both ZIPs were downloaded from Kaggle, checked against their GPU-side SHA-256, and passed ZIP CRC validation. Five fail-closed source/launcher tests passed locally and on Kaggle. Exact rational adjudication is post-run analysis of measured operands, not a substitute CPU model experiment.

[Isolation source and draft PR 180](https://github.com/FPC-effortless/cdl-attention-experiment/pull/180).

## Qualification boundary and next step

This closes the original-T4 failure reproduction and localizes the first divergent operation. It also verifies fresh-process next-update restoration within each execution path. It does not qualify compiled-versus-eager updates, exact first-batch predictions, split-prefix/contiguous inference, cached decoding, optimized throughput, or longer-run stability.

A candidate must preserve eager-compatible rounding through the complete forward/backward path, then pass the unchanged native preflight in a fresh process. Disabling contraction for one captured scan is insufficient; previous Blackwell evidence already showed that such partial policies can still fail at full-model scale. Rerun all five original numerical preflights only after native qualification, before releasing the twelve planned fits. No training launch is authorized by this diagnostic result.

## Recovery navigation

[Draft PR 181](https://github.com/FPC-effortless/cdl-attention-experiment/pull/181) adds a root research entry point and a 20-record public crosswalk retaining 223 source-hash records. It links the existing authorized evidence index and preserves missing, withdrawn and failed studies as such. This improves discoverability; it does not recover the 15 missing originals, resolve private dependencies, merge PR 65, or certify the historical programme.
