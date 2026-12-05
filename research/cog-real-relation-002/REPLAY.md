# Reproduce COG-REAL-RELATION-002

The private archive contains sibling directories `cog-real-relations`
and `cog-real-relations-002`. On GitHub, the experiment directory is
named `cog-real-relation-002`; for a standalone replay, copy it to
`cog-real-relations-002` and copy the prior experiment to the sibling
`cog-real-relations` directory. Put the three frozen local
RELATION-001 checkpoints and their metric JSONs in that sibling.
Use the pinned upstream corpus and checksums from RELATION-001.

```sh
cd cog-real-relations-002
ln -s ../cog-real-relations/upstream upstream
for seed in 107 113 127; do
  python -u evidence.py --seed "$seed" --epochs 4
done
python analyze_002.py
python audit_evidence.py
python measure_002.py
```

Python 3.12.16 and PyTorch 2.10.0+cpu, one thread per fit. No GPU was
needed. The high-precision thresholds use a fixed grid from 0.975 to
0.9995 and require at least 30 dev predictions. Tie thresholds and
checkpoint selection depend on dev only. The test split is the same
previously scored held-out benchmark used in RELATION-001.

Package verification: run `sha256sum -c SHA256SUMS` from the extracted
ZIP root. Frozen source checkpoint state dicts use `weights_only=True`
on read. The package contains source, scores, measured timings, model
weights, prediction IDs and run logs, not corpus article text.
