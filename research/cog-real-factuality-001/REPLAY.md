# Replay

Use Python 3.12.16 with torch 2.10.0 CPU, NumPy 2.3.5 and PyArrow 26.0.1 (versions from the original run).

```sh
bash fetch_data.sh
bash fetch_alignment_source.sh
python audit_alignment.py
OPENBLAS_NUM_THREADS=1 python train.py cpu
OPENBLAS_NUM_THREADS=1 python lexical.py
python summarize.py
```

Inputs are the primary research [UDS factuality project](https://decomp.io/projects/factuality/), the [Waterloo release](https://huggingface.co/datasets/compling/event_factuality) at the exact revision pinned in the fetch script, and [UD English-EWT r1.2](https://github.com/UniversalDependencies/UD_English-EWT/tree/r1.2) for independent token alignment. The dataset has naturally occurring text with human labels. The binary conversion is the provider's, not a format used for direct comparisons to the original published scalar factuality scores. No dataset text is redistributed in the handoff.

The same target predicate is indicated to both neural models. The target labels and original parse are withheld. The evaluation uses original sentences; the mixed-label slice is selected by annotations solely during scoring. A positive label is annotator-assessed factuality as expressed in the language, not external verification of a real-world claim.
