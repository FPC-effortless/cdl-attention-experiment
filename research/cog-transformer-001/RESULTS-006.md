# COG-TRANSFORMER-006 — methodology correction

## Revised claims
Preallocated GQA versus direct native single-token update, same host, one-real-update weights, all paired logits identical:
https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/48915907918
| Context | GQA B/s | Local B/s | Assisted B/s | Native B/s |
|---:|---:|---:|---:|---:|
| 512 | 118.542 | 87.166 | 85.468 | 86.744 |
| 8192 | 64.794 | 88.168 | 70.638 | 86.935 |
| 16384 | 36.955 | 87.168 | 73.771 | 86.649 |
| 32768 | 18.940 | 87.657 | 74.289 | 87.445 |
Local/GQA ratios .735, 1.361, 2.359, 4.628. Earlier 2.57x at 8K was reference-cache dependent; no GPU or 5x claim.

Seed17 native 2.514355 and full hybrid 2.510945 BPB at 2,007,040 targets (factorial run 48915756645, jobs 150443354461 and 150443354439); original local 2.510002, hard assisted 2.504560, GQA 2.988460. Native and full attention controls suggest little demonstrated value of attention on this early loss panel; frontend control remains pending. Native heldout continuation BPB 2.605872 at 512 vs 2.607332 at 8192; full hybrid 2.595926 vs 2.603071 (16 documents, 8192 suffix bytes per length). This is not direct factual recall.

## Deterministic boundary perturbation
https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/48919749980
Real 4096-byte input, one actual optimizer update, three attention layers, four epsilons, both policies, 24/24 actual membership swaps. At layer 3 identical original competing block pair (20,10), same call/token, center .68192327; eps 1e-7 realized score distance 2.38418579e-7. Hard logit delta .0097913146 vs fade 9.536743e-7, ~10267x smaller. No argmax mismatches. Worst observed sensitivity ratio hard/fade:
1e-7: 41067.75/4; 1e-6: 4831.647/.476945; 1e-5: 488.905/.0476834; 1e-4: 48.9526/.0658522. Different downstream policies can select different natural boundary examples, so the overall maxima are not paired observations; layer 3 is same initial competition. Real arithmetic smoothstep makes entering/leaving weight zero at threshold, with a positive local normalizer. Finite precision and other network discontinuities remain; this is not global Lipschitz certification. Repeat on trained weights.

## Evaluation plan
- Freeze 24-cell matrix at 245 updates, analyze paired differences by seed; report all individual seeds, mean, spread and a paired 95% t interval (df 2; exploratory, wide). Do not treat bytes as independent replications. Report failed/missing cells separately. Report per-seed frontend fraction (GQA - frontend)/(GQA - local) only where denominator positive; do not interpret as exact causal partition (interactions and width matching).
- WikiText dev remains a language-model benchmark; 8M exposure does not establish asymptotic capacity. Separate shared subword tokenizer experiment and equal-training-compute comparison required before architecture superiority claim. Do not start new large fits until controls and checkpoint retention are resolved.
- Natural SQuAD dev four-option likelihood test (original dev SHA256 95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9), fixed seed 601, 32 distinct titles, equal byte-length answer choices, heldout WikiText distractor, evidence vs same-length no-evidence and archive-cleared intervention at 128/1024/2048/4096/8192 distractor bytes. Report actual distance, case-level scores, correct-answer margin and paired evidence lift. Not standard SQuAD EM/F1 or a contamination-free benchmark (Wikipedia source overlap possible). Zero-shot likelihood tests reduce instruction-format confound; a negative result is not proof memory cannot learn retrieval. No synthetic quality training.
- GPU capacity script: fixed CUDA allocator cap, same precision and preallocated GQA, common real input, chunked prefill, batch sweep, aggregate decode throughput, per-stream latency, peak reserved/allocated and OOM. Initialized weights; not yet executed, not a production optimized baseline. Allocator cap excludes context/driver memory; also report initial free and device usage. Require matched latency/SLO for product throughput claims.

## Checkpoint retention
preserve_checkpoint.py verifies source hashes, finite weights, strict safetensors reload equality and SHA256. --upload requires HF_TOKEN and HF_PRIVATE_REPO for an existing private model repo, refuses non-private targets, uploads to content-addressed path, downloads from exact revision and verifies hashes. No credentials or repo identity verified in session; no actual remote upload. Optimizer state is not exported by safetensors package (retain full training checkpoint separately in private storage for resume).
Current running jobs have immutable workflow definitions and were launched without trained-weight artifact retention. Cannot add export step retroactively via available connector. Do not publish weights in this public repository's artifacts. Tooling test first validated 32-title natural panel, then failed due to missing NumPy for safetensors; fixed dependency and relaunched 48920134381. No additional full training jobs launched in this audit. Existing factorial queue not cancelled.
