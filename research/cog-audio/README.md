# Woyengi Audio research

Canonical ledger: [#152](https://github.com/FPC-effortless/cdl-attention-experiment/issues/152).

AUDIO-001 through 004: 87 independent reported fits, 370 archive members. Exact archive digests in archive-index.json. Original binary custody is PENDING; the public repository does not contain the original soundfont-derived samples or checkpoints. Keep them in an authorized private evidence repository; verify original ZIP bytes and per-file hashes before marking custody complete. Generated arrays omitted from previous archives must be regenerated using the pinned provenance.

## Execution policy

- Preregister source commit, data license/split/content digest, parameter budget, batch sequence, exposure, paired seeds, baseline arms and metrics.
- Use GitHub Actions for bounded engineering checks and measured small CPU runs, Kaggle GPU for substantial audio training. Never silently fall back to CPU when CUDA is requested.
- Preserve all runs, including failures, in GitHub-linked immutable evidence; write remote IDs immediately. Temporary job artifacts are not permanent custody.
- No paid compute without approval, credentials in commits, protected test tuning, or publication of restricted audio.
- AUDIO-005: recorded music, 44.1k stereo, bass/drums/other/vocals, 1M HH/U/GRU/GQA, seeds 11/23/37. MUSDB18-HQ official 86/14/50 split; data authorization and GPU preflight required. Proposed 10k steps initially; freeze a scientifically adequate budget after engineering calibration. Existing runner widens FFN at D=64, so 3M/10M require actual width/depth design and independent validation.
- Existing AUDIO-004 runner is CPU-smoke-tested only, centered STFT, independent offline chunks, no resume CLI, no full-song evaluation. This is not a real-time claim.

AUDIO-005 scientific runs: zero until real licensed data and CUDA evidence. See issue #152 for historical results and blockers. 
