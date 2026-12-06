# Native COG-040 continuation input receipt

This is not a new model or training result. It supplies real language data for the slot-routing branch’s unchanged native COG vs independent slot reads comparison. Both arms use identical documents, GPT-2 tokenizer, sampled windows and next-token objective. Do not combine the TRI contextual writer or Sparse 003 with this comparison.

The newer COG-LM-CONTEXT-001 Library archive is a source-only proposal for a different branch: byte-level TRI, contextual background writing rather than structured slot reading. Its seven files contain no trained weights, dataset, or run results. Keep its writer experiment separate; these GPT-2 JSONL inputs are not drop-in TRI byte-tape inputs.

Downloaded Salesforce WikiText-103 raw train and official validation from the exact revision in WIKITEXT_MANIFEST.json. Reconstructed articles by the corpus's single-equals top-level headings (subheadings stay inside articles); retained original row text and normalized only duplicate-screen fingerprints. Official test was not downloaded. Validation comprises 60 distinct articles, all at least 257 GPT-2 tokens. Training retains 28,851 parsed articles after dedup and screening. Exact normalized titles/documents and shared normalized 30-word-or-longer source lines were screened; fuzzy duplicates and pretraining overlap were not excluded exhaustively. Keep validation out of gradient updates.

Rebuild using only the three public Parquet URLs in the manifest. Download each to its manifest filename and compare SHA-256 before parsing. Use Python 3.12, PyArrow 26.0.1 and Tokenizers with the GPT-2 tokenizer JSON whose SHA-256 is recorded. Then run:

```
python prepare_wikitext.py PARQUET_DIR GPT2_TOKENIZER_JSON PACKED_OUTPUT_DIR
```

Rebuilt output hashes must equal the frozen manifest before dispatch. The original pinned seed-8242 checkpoint (expected SHA-256 54f5195d2f7f9b09055810f10a1f4eb1e2d81ce983939ec1bccb0963093305e9) was not recoverable from the cited Library archive or found via approved searches. No model weights changed and no GPU run was started. No data text or checkpoint is committed.
