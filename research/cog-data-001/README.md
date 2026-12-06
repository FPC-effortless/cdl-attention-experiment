# COG-DATA-001 — unified training corpus

Status: prospective development/research corpus for MiniMind, NanoChat, NanoGPT and NanoCOG. See #163. The builder is not a completed dataset. No GPU fit or full remote build has been verified.

## Research use
Include research-permitted non-commercial sources; commercial permission is not a selection filter for this development phase. Preserve upstream provenance and license labels. Respect applicable research-use and redistribution terms. Do not commit raw corpus, credentials, protected evaluation material or private checkpoints to GitHub. Keep materialized artifacts in authorized private storage.

## Run
From this directory, on a network-enabled CPU or MoLab session:

    python -m pip install -r requirements.txt
    python -m unittest -v
    python build.py --out corpus-v0.1 --acknowledge-research-only

Use a fresh output directory. Repeat with --pins previous/revisions.json and identical dependency versions. Preserve manifest.json, revisions.json, tokenizer.json, recipe.json and stage JSONL files privately. The builder aborts on unmet quotas or source errors. No interrupted-build resume yet. Partial output is not a scientific training corpus.

## Proposed quotas
- Pretrain: ClimbMix 160M, FineWeb-Edu 80M, OpenWebText 48M, MiniMind mini 32M text tokens. Whole-document quotas can overshoot slightly.
- Midtrain: 32M additional long-context tokens, minimum 2048 tokens/document; exact duplicates from pretrain excluded.
- SFT: 55k examples (30k Smol-SmolTalk, 10k MiniMind, 10k MMLU auxiliary, 5k GSM8K).
- DPO: 5k preference pairs.
- RL: 2k RLAIF, 2k agent, 2k math prompts; metadata unverified, no executable rewards provided.
- Shared 8192-target byte BPE trained on train-partition text.

## Scientific controls
Hash-based 98.5/1/0.5 split before caps; exact document/structured deduplication; shared known prompt groups cannot cross partitions. Reserve official MMLU, GSM8K and Smol-SmolTalk test prompts. Near-duplicate and substring contamination, PII, source schema compatibility, actual license applicability, protected SQuAD/DWIE/LongBench/LongMemEval and other evaluation audits remain outstanding. Do not claim a scientific freeze until these are complete.

Output is stage-specific train/validation/test JSONL with repository, revision, upstream split and source ID. Structured token inventory is not assistant loss-token count. Trainers must share chat formatting, loss masks, exact packed input batches, data order, token budget and context policy. Native architecture adapters not included here. RL prompts require validated reward implementations and sandboxed tools. Teacher-generated examples do not count as independent real-world evaluation evidence.

Original local package passed 8 offline schema tests. GitHub source has been transcribed with minor comment/import differences; remote test execution is not yet verified. No network integration result is claimed.
