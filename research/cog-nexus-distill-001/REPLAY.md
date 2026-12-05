# Replay COG-NEXUS-DISTILL-001

Use the verified fold and the three local COG encoder checkpoints from the
[DWIE handoff](../cog-dwie-001/REPORT.md), with the pinned MiniLM model and
seed-107 extraction head from the
[pretrained reference handoff](../cog-dwie-pretrained-001/REPORT.md).
Recreate their folder layout first: `cog-real-relations-002/dwie-benchmark`
and `cog-dwie-pretrained` are siblings of `cog-nexus-distill`. Only the
former carries the verified researcher-local source/derived corpora.
Verify the source corpus and MiniLM hashes from those studies.

From `cog-nexus-distill`, using Python 3.12.16, PyTorch 2.10.0+cpu,
and the pinned dependencies of the MiniLM reference:

```sh
export PYTHONPATH="$PWD/../cog-dwie-pretrained/deps"
export TOKENIZERS_PARALLELISM=false
python verify_proposals.py
python -u distill.py --threads 3
python summarize.py
python time_student.py
```

If the dependencies are installed directly in your environment, leave
out the PYTHONPATH line. The checks compare complete predicted span
lists for both batching paths on every training article and every seed.
No MiniLM states are computed on dev or the benchmark articles.
Checkpoints and probability thresholds are chosen on dev F1 alone.
The student inference path is the same frozen COG encoder and
endpoint-only scorer for all arms. The teacher, regularizer and
soft targets are absent at inference. The adjacent row roll is a
correspondence-disruption control, not statistically independent
permutation across whole documents.

The private results handoff includes checkpoints, per-article prediction
IDs, matched split metrics and complete run logs. It deliberately
does not carry news article text, feature arrays, or original third-party
model weights. Verify `sha256sum -c SHA256SUMS` before use.
