# Independent replay and archive recovery

Ledger: https://github.com/FPC-effortless/cdl-attention-experiment/issues/158

Use a fresh clone of the research/cog-pixel branch or immutable source/results commit c596a9d70313088423625f89536c1bee32864043. Work in research/cog-pixel. Run:

    python restore_raw.py

Tested locally twice against the exact GitHub-verified source and raw archive bytes: PIXEL-002 137 manifest entries verified, 12 original model.pt files missing; PIXEL-003 111 verified, 10 original model.pt files missing. Restores 92 raw files, refuses differing existing files, checks SHA-256. This is not an original checkpoint restore.

Environment for PIXEL-003: Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, Pillow 12.3.0; use a CPU PyTorch wheel and exact package versions. Preserve package and platform receipts on any replay. Fonts used by sheets.py require DejaVu Sans at the documented paths. No guarantee bitwise training replay on different hardware.

To reproduce from scratch, copy pixel002 and pixel003 to separate fresh work directories, excluding historical runs and logs (retain the original repository read-only). Keep the restored procedural.npz, captions.json and image_hashes.json exact. Follow pixel002/PIXEL002_README.md and pixel003/README.md; run each launch.sh with bash after making logs/. Do not overwrite historical results. For PIXEL-003 audit_v2.py, use --old-root pointing to the recovered PIXEL-002 directory containing its original order arrays/configs. Re-run the aggregate and panel scripts. Compare new receipts against the original summaries; do not relabel new weights as the original archives.

## Original checkpoint custody

The current connector has verified source and small binary evidence but has not provided a working release-asset upload path for the original large archives. The full originals are available as the conversation's downloadable files:
- COG_PIXEL_001_ENGINEERING.zip: fda7df5cb553c8b388de5521dd18eae99c851610cdff514cee11b8206e0e6727 (already committed).
- COG_PIXEL_002_EVIDENCE.zip: 76494696 bytes, 7dd44a7b6b1e8ede4ae013420bfa23fcf09a03c9fdf019edc483d34673bf48bd.
- COG_PIXEL_003_EVIDENCE.zip: 63548539 bytes, 437ee1d8c16c0a7c4e371607e35a3f18b32af095ed4dcca9b174dd539fb8aac0.

With authorized access to the original files, the repo and an authenticated GitHub CLI, verify the SHA-256 values, create an approved release or use approved LFS storage, upload both exact archives, download to a fresh location, verify the same SHA-256 values and all internal manifest entries, then attach the exact asset URLs and readback receipt to issue #158. Do not run release or paid compute automatically. GitHub Actions artifacts expire, so are not sufficient as sole persistent evidence. If an upload fails, preserve the original hashes and retry custody separately. Do not close the ledger while the original files are missing.

## Next research step

PIXEL-004 remains a proposal. The caption mean-pooling repair has real but weak counterfactual sensitivity; transparent greedy outputs remain universal. Test longer exposure and explicitly compare balanced foreground likelihood, silhouette-first generation, direct colour/shape learnability and raw-caption control. Keep conventional baselines and protect an untouched final test. See pixel003/README.md and ledger for requirements.
