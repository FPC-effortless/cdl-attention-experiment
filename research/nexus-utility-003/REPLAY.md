# Reproduce NEXUS-UTILITY-003

1. Use Python, NumPy, scikit-learn and threadpoolctl. Exact installed Python/NumPy/scikit-learn versions are in the result manifest. No accelerator, pretrained weights or external service needed.
2. Download the authors' [Revision Flagging archive at a pinned commit](https://raw.githubusercontent.com/TalSchuster/talschuster.github.io/152c9639f1e33ca295d0776b618c17884088f72f/static/vitaminc_flagging.zip). Do not use the larger fact-verification archive (it includes constructed evidence). Expected SHA-256: `7e13400c6c2f1aeca8a084eedbdbb3dff797d3660c93b9229fdeb85ebd82006e`. The archive and original text are not redistributed.
3. Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py upstream.zip --out fresh`. The script fails closed on post-filter split overlap. Its dev lock freezes policy thresholds before final test features are computed. Profiling times vary across hosts.
4. Run `python verify.py fresh` to check all thresholded test confusion counts against the saved scores. The private evidence bundle also includes scores and compressed NumPy weights. No raw text, page titles or model execution from untrusted weights is required.
