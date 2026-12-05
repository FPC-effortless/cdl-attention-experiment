# Replay DWIE validation (no benchmark texts shipped)

1. Obtain the two COG predecessor directories from the immutable
   [RELATION-001](../cog-real-relation-001/REPORT.md) and
   [RELATION-002](../cog-real-relation-002/REPORT.md) branches. Keep
   `train.py`, `audit.py` and `analyze.py` in `cog-real-relations`
   beside `cog-real-relations-002`; place `evidence.py`,
   `analyze_002.py` and `measure_002.py` in the latter. Place this
   experiment's scripts in its `external` subdirectory and the
   predecessor's `stage_dwie.py` at its root.
2. Run from the `cog-real-relations-002` directory. Python 3.12.16,
   PyTorch 2.10.0+cpu, NumPy and PyArrow 26.0.1 were used. Keep the
   same versions to replay; CPU timing also depends on hardware.
3. Stage and verify the texts using the original official labels and
   exact hashes before training:

```sh
git clone https://github.com/klimzaporojets/DWIE.git dwie-upstream
git -C dwie-upstream checkout 575e0be3e6f980b77152f587b26530082f94a6c1
curl -fL -o /tmp/cog-dwie.parquet https://huggingface.co/datasets/DFKI-SLT/DWIE/resolve/4c7962803a9764b8ea5672dfcfbf3b0d62a77877/Task_1/train-00000-of-00001.parquet
python external/bulk_custody.py /tmp/cog-dwie.parquet
PYTHON="$(command -v python)" bash external/run_dwie.sh
python external/summarize_dwie.py
```

The mirrored file's name says train; it contains all official document
IDs. Its splits are ignored. The official standoff JSON files provide
the labels and train/test tags. `bulk_custody.py` verifies the mirror
article body against the original article hash and mention alignment;
`convert_dwie.py` refuses to train below the registered source-coverage
gate. The bulk archive hash and counts are in `CUSTODY_SUMMARY.json`.
The private handoff contains per-document custody evidence and training
checkpoints, but not source news text or the derived text-bearing dataset.

The comparator reads full raw document tokens to predict entity spans
and directed relation triples; annotated reference relations and spans
are used at inference only by the evaluator. For cross-sentence
membership, original mention beginnings are assigned to the fixed
sentence segmentation independently of whether the span can be
represented by BIO tags. Require a mapped original beginning for both
endpoints when assigning this slice, and retain every triple in the
overall denominator. In this corpus there were 64 training relation
classes; one class seen later never appears in training; it is not
excluded from evaluation. This evaluator differs from the original
paper's scoring, so original leaderboard numbers are not directly
comparable.

Check `sha256sum -c SHA256SUMS` from the root of the private archive.
Recovered model checkpoints are ordinary PyTorch state dictionaries,
read with `weights_only=True`.
