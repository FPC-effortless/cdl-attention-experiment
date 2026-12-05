# Reproduce COG-CLARK-PACKING-002

Use the original [CLARK-News full release](https://github.com/belindal/ERASE/tree/b93f898780b3cf40fedd4e9a00c51af9a27688bc/CLARK_news/full), the [QA-trained MiniLM checkpoint](https://huggingface.co/deepset/minilm-uncased-squad2/tree/934656cdda79824eabf503ed56e15c01ddbdbe3f) (write its commit hash to `REVISION` inside the local download), and the COG tokenizer from the [prior study](https://github.com/FPC-effortless/cdl-attention-experiment/blob/3925e84790bec2b30073a1e3a6947ab82e0fe04c/research/cog-clark-reader-001/REPLAY.md). Verify digests in evidence/RESULTS.json. Runtime Python 3.12, PyTorch 2.10.0+cpu, transformers 4.57.1, tokenizers 0.23.3. No training or private research inputs are required.

```sh
python packing.py /path/to/cog-tokenizer.json /path/to/CLARK_news/full /path/to/minilm-dir --out evidence
python report.py
sha256sum -c SHA256SUMS
```

The archive includes row-level correctness, anonymized input and prediction hashes, pair indexes, and source/config digests, not raw news text. When recreating artifacts on a different platform, compare paired rows and summary counts; close floating-point score ties can differ between builds. `report.py` asserts the three primary published baseline counts, matches paired rows across arms, and independently reconstructs literal and exact pair totals.
