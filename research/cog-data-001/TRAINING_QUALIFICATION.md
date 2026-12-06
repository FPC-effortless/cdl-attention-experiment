# Training qualification addendum (2026-12-06)

Status: data preparation and engineering only. This supersedes any interpretation of the 320M-token corpus as adequate pretraining or an architecture-qualification budget. The successful full build at 28ef716300c8723fbb4f598a6385a6256a131982 produced 518,051 records, independently retokenized 5,221, and verified exact record integrity, split isolation and source quotas; broader benchmark contamination, privacy, quality, and durable private preservation remain open. No new training or architecture changes are authorized by this addendum; existing jobs and evidence are not changed.

## Budget calibration (prospective, not optima)

32M parameters at 20/100/300 reference subword-equivalent tokens per parameter correspond to 640M/3.2B/9.6B subword tokens, respectively. At 1M and 10M the analogous grids are 20M/100M/300M and 200M/1B/3B. These are planning points, not mandatory training amounts or evidence of convergence. Exact size and ratio grid must be jointly reviewed against available GPU compute. The current 320M text-token corpus is an initial materialization, not an adequate final corpus. Expand unique data before relying on repeated exposure; record distinct documents, byte coverage, repeated presentations and training targets separately.

Two comparison tracks: (A) shared tokenizer and identical data order/batches for all compatible models; (B) native tokenizer/output mechanisms with the same underlying raw text, held-out bits per byte and separately measured native token counts and context coverage. Do not force a tokenizer change into a native architecture and call it unchanged. Report total/trainable/nonembedding/active parameters. Byte conversion must use measured original UTF-8 bytes / BPE content tokens (excluding EOS), by source and stage. Native special tokens, packing, padding and loss masks need separate accounting.

## Admission gates before substantive training

- Freeze exact native model sources, hypotheses, protected evaluations, corpus quality and privacy audit, near-duplicate/substring benchmark decontamination, tokenizer and data manifests, durable private storage.
- Derive component-level forward/backward FLOPs and optimizer costs; profile actual GPU kernels, uncovered operations, peak memory, precision, elapsed time and throughput. Dense 6ND is a reference only. Confirm GPU access, total available GPU-hours, checkpoint capacity and resource allocation.
- On real development data, calibrate LR, effective batch, optimizer, warmup/decay (including stable schedule and decay forks), clipping, initialization, normalization, precision and context length, with equal tuning resources for each family. Record failures and learning curves.
- Fit architecture/tokenizer-specific held-out loss surfaces across size, data and compute, including common-FLOP frontiers. Quantify uncertainty and justify adequate pretraining and downstream competency before confirmatory evaluation. Do not select or reject architectures from exploratory undertraining.
- Compare equal-parameter/data, equal-FLOP, equal-wall, and equal-quality inference tracks. Record lifecycle training/inference tradeoffs with explicit workload assumptions; no inferred token counts from a priority weight.
- Conduct matched pretraining, midtraining, SFT, preference and validated RL stages with native output, common evaluation and paired seeds only after gate approval. No synthetic-only qualification, oracle routes or separate answer readers.

## Current blockers
No GPU connection or actual architecture FLOP/recipe/scaling results verified. The public runner retains aggregate receipts only; full corpus was deleted after qualification. No durable private corpus has been verified. The corpus-byte audit change is pending live verification. Do not launch substantive training from this branch until a reviewed quantitative plan and admission receipts exist.
