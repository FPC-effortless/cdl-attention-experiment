# Reproduce COG-JEPA-001

Sources: [DWIE pinned manifest](https://github.com/klimzaporojets/DWIE/tree/575e0be3e6f980b77152f587b26530082f94a6c1), [DWIE custody and reconstruction](https://github.com/FPC-effortless/cdl-attention-experiment/blob/c86e14bc4577a4948f95c6e83bde934649cd6bfb/research/cog-dwie-001/REPORT.md), [CLARK-News full](https://github.com/belindal/ERASE/tree/b93f898780b3cf40fedd4e9a00c51af9a27688bc/CLARK_news/full), [SQuAD train-v1.1.json](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json). No raw third-party documents are included in this research archive.

    python audit.py DWIE_JSON_DIR DWIE_MIRROR_CUSTODY.json CLARK_FULL
    python qa_guard.py train-v1.1.json CLARK_FULL
    python train_jepa.py data/LOCAL_DWIE.jsonl data/AUDIT.json --out preflight --preflight
    python views_check.py preflight/tokenizer.json data/LOCAL_SQUAD.json CLARK_FULL
    python train_jepa.py data/LOCAL_DWIE.jsonl data/AUDIT.json --out gpu
    python qualify.py gpu data/LOCAL_SQUAD.json data/QA_AUDIT.json CLARK_FULL data/AUDIT.json --out qualify

The final two commands require CUDA. Local checks used Python 3.12, torch 2.10.0+cpu, tokenizers 0.23.3. Train on one matched CUDA device, BF16 if available otherwise FP32. Use the same launcher arguments and collect all nine fit receipts; a partial launch is not a completed comparison. To regenerate the private MoLab notebook, run python build_molab.py --slim; provision CUDA, upload the gzip it generated, and launch once. Download receipts and checkpoints before the sandbox expires.
