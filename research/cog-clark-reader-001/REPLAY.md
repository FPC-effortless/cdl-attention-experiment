# COG-CLARK-READER-001 replay

This is a frozen-backbone extractive reader transfer check, not a new COG architecture. COG-Liquid is a hybrid containing three sliding attention blocks. It is not the attention-free COG candidate. All reported forward passes ran on CPU.

Inputs:
- [SQuAD 1.1 official training JSON](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json).
- [Pinned CLARK-News real articles and supervision](https://github.com/belindal/ERASE/tree/b93f898780b3cf40fedd4e9a00c51af9a27688bc/CLARK_news/full). Not the CLARK synthetic conversations.
- The six frozen COG-Liquid/GRU checkpoints, tokenizer, identities and receipts are from [the original training run](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46564856445). See `evidence/RESULTS.json` for original input/checkpoint SHA-256. Alternatively unzip the separately archived `COG-CLARK-READER-001-replay-weights.zip` and set `--artifacts replay-weights`. The replay package omits optimizers and RNG snapshots, retains the exact original model tensors (every tensor equality checked), and includes receipts tying each copy to the original digest. Replay archive SHA-256: `626034bc8dce3fb50425679d668a5be95ed6073a9ed3c5da5afde6ea7f9b4cb7`.
- Python 3.12, torch 2.10.0+cpu, tokenizers 0.23.3. The model and intake source are included.

Replay:
```sh
python run.py --artifacts /path/to/artifacts --clark /path/to/CLARK_news/full --squad /path/to/train-v1.1.json --out evidence
python summarize.py > evidence/SUMMARY.json
```

The input is question + separator + passage within a 192-token budget. Select the same top five BM25 + fixed recency documents as the earlier intake recipe. Take one lexical-overlap window per article. The reader uses a span head trained with SQuAD supervision only, with article-disjoint validation for epoch selection. No CLARK training, checkpoint selection, article gold IDs, answer choices, or answer strings used by the reader. The evaluator uses answers/links to admit the same unique, mapped nonbinary cohort as the earlier audit. Earlier whole-release intake analysis means this is a held-out-from-training transfer benchmark, not a globally untouched corpus.

Maximum answer span is 20 BPE tokens. Normalize case, punctuation and articles; no alias fitting. Report numbers separately for top document and top-five max reader score over its null score. The latter is not a calibrated confidence score or abstention policy. The gold literal-present statistic is token-boundary text coverage, not a strict upper bound on acceptable aliases, or proof that a passage states the answer in the correct context. Pairs are scored once per eligible transition; the descriptive bootstrap clusters by question, conditional on the six frozen backbones and three head initialization seeds. The output identifiers and proposed answers are hashed; article and question text are not packaged. Candidate selection does not persist a learned memory state between timestamps.

Additional read-only checks from the pinned inputs:
```sh
python verify.py
python coverage.py /path/to/tokenizer.json /path/to/CLARK_news/full --wide > evidence/FULL_ARTICLE_COVERAGE.json
python sq_check.py /path/to/artifacts /path/to/train-v1.1.json > evidence/SQUAD_VALIDATION.json
python report.py
```

Secondary unmatched reader: download `config.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt`, and `model.safetensors` from the exact public MiniLM revision recorded in `evidence/REFERENCE.json` and save that revision in a plain `REVISION` file in the same folder. Verify the file digests against the receipt. Install Transformers 4.57.1; score with `python reference.py /path/to/cog-tokenizer.json /path/to/CLARK_news/full /path/to/minilm-dir > evidence/REFERENCE.json`, then `python reference_note.py` after rendering the primary report. The public model files are not copied into the evidence bundle.

When replaying compact weights, the receipt's `checkpoint_sha256` is for the compact container, not for the original training checkpoint. Compare predictions and metrics, not torch serialization metadata or container hashes. To recreate the relation-type breakdown, run `python by_type.py /path/to/CLARK_news/full/questions.csv > evidence/BY_TYPE.json`.
