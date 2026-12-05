# Reproduce NEXUS-ASYMMETRY-006
Requires Python 3.12 and PyTorch 2.10 CPU. There is no training dependency on the prior private transcript checkpoints, and no raw sources in the evidence archive.

- Recover [DWIE original-text staging](https://github.com/FPC-effortless/cdl-attention-experiment/tree/c86e14bc4577a4948f95c6e83bde934649cd6bfb/research/cog-dwie-001) and the source custody JSON. Use the author's [pinned CLARK-News corpus](https://github.com/belindal/ERASE/blob/b93f898780b3cf40fedd4e9a00c51af9a27688bc/CLARK_news/full/external_sources.json). Restore the five files listed in technical-sources.tsv (previously fixed technical panel), as SLUG.txt.
- Run: OMP_NUM_THREADS=1 python train.py --custody MANIFEST.json --dwie PATH --clark external_sources.json --technical PATH
- Run: python verify.py
- Reported timings are optimization loop duration on one CPU thread, not inference timing. There are no auxiliary weights in deployed checkpoints. Train from scratch is deterministic in this setup; hardware/runtime numeric differences may change digests on independent systems.
