# CMT Tiny Shakespeare matched training

This is an isolated CPU pilot on a pinned Tiny Shakespeare source revision.

## Arms

- **CMT-001**: independent differentiable implementation of the two-pole interval equations recorded in the CMT-002 protocol.
- **CMT-002**: existing trainable implementation, unchanged.
- **Centroid**: mean-only interval control with 254 cells, the protocol's equal-saturated-state-budget setting.
- **Full GQA**: uncompressed full-context attention control.
- **Local GQA**: 512-byte sliding-window control.

CMT-001 and CMT-002 are two implementations of the same mathematical CMT mechanism, not different architecture hypotheses. Their separate training jobs test implementation parity and reproducibility.

## Matched protocol

- All arms use the same 17,212,800 trainable-parameter projection/network shape.
- Fresh random initialization for each seed; seeds 17, 29, and 43.
- Byte-level input from Tiny Shakespeare, fetched at immutable upstream commit 6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e.
- Contiguous 90% train / 10% validation split; corpus bytes and sampled training tapes are SHA-256 recorded.
- Each seed receives exactly 262,144 next-byte targets per arm, context 1,024 bytes, batch 2, AdamW.
- CPU-only GitHub-hosted runners. This is not a GPU throughput comparison.
- Seed-17 model weights are saved as an Actions artifact; all seed receipts and curves are copied back to this branch.

The CMT-001/CMT-002 seed-17 runs also test an 8,768-byte sequential validation prefix and confirm the first capacity-driven interval merge before scoring the following 256 bytes. The 8,768-byte boundary is derived from the implementation: 512 raw bytes + 129 archived blocks, with the 129th cell triggering the 128-cell cap.

## Claim boundary

Tiny Shakespeare is a small character/byte-level pilot. It is useful for verifying end-to-end training, comparing the implementations, and catching regressions. It cannot establish general language quality, retrieval competence, long-document reasoning, or superiority over modern pretrained LLMs. The 1,024-byte training windows create archive cells but do not reach the first forced merge; that event is checked separately by the long-prefix inference diagnostic.
