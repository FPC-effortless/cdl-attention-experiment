# COG-MIRAGE-WALSH-002: compression and combined memory

Prospective protocol, 6 December 2026. Parent implementation: [PR167](https://github.com/FPC-effortless/cdl-attention-experiment/pull/167), commit `b9d7b907680e57532db0bbe906015d4c9f150cf2`. Original files and original screening results remain unchanged.

## Questions and evidence boundaries

1. Does the Walsh-banded channel mixer retain Native HH's byte-language quality while reducing whole-model weights and measured compute?
2. Does Walsh contribute beyond the identical banded gate without a basis change?
3. Does a similarly sized dense GEGLU perform as well or better?
4. Do physically pruned slow channels and a causal, source-separated cross-layer bus help enough to justify their parameter, state and runtime costs?

Language loss is one endpoint. Neither loss equivalence nor passing numerical checks establishes retained intelligence, semantic binding or long agentic task competence. The separate semantic adapter scores exact raw-text answers, complete counterfactual families and session restoration. A capability claim also requires that the unmodified reference actually demonstrates that capability on a qualifying dataset. If all arms fail, relative parity is not success.

## Architecture and primary comparisons

All COG arms retain the identical source-pinned HH local encoder, native recurrence, addressing, reader/writer, associative delta memory, embedding and tied output. The original A0 attention model is retained as a historical approximately 1.08M-parameter control. It is not parameter-matched to compressed COG.

| Arm | Total stored parameters | Purpose |
|---|---:|---|
| native | 1,077,504 | Unmodified Native HH |
| walsh | 277,926 | Walsh-banded GEGLU |
| band | 277,926 | Identical gate/bands without Walsh |
| dense_small | 277,704 | Similar-size dense GEGLU |
| transformer | 1,077,024 | Historical A0 |
| native_slow | 1,084,192 | Slow state on native HH |
| walsh_slow | 284,614 | Slow state on compressed HH |
| band_slow | 284,614 | Walsh control with slow state |
| native_cross | 1,086,930 | Source-separated bus on native HH |
| native_geo | 1,086,930 | Geometric routing versus native_cross |
| combined_cross | 294,040 | Walsh + slow + bus |
| combined_geo | 294,040 | Same combination with geometric routing |

The 12 arms use three paired seeds, 17/29/43: **36 fits**. This is a targeted ablation matrix, not a complete factorial. Named primary contrasts are walsh–band, walsh–dense_small, walsh–native, native_slow–native, walsh_slow–walsh, walsh_slow–band_slow, native_cross–native, native_geo–native_cross, combined_cross–walsh_slow and combined_geo–combined_cross. Other comparisons that change multiple mechanisms are descriptive.

The combined model is a hypothesis. Source-separated bus slots do not prevent interference within native delta memory, nor guarantee faithful decoding. No fixed identity catalogue, gold role, gold address, supplied answer, full-history attention or new latent-loop controller is introduced into COG arms. Reflections and the separate full pretrained LFM conversion are deliberately outside this experiment; see SYNTHESIS.md for evidence and exclusions.

## Exact mixer

At hidden width 128, use an odd band of 17, retaining the approximate 65/512 ratio of Mirage. Apply the normalized, sequency-ordered Walsh transform over **channels within each token**, never across token time:

`u = W x; y = W B_out [GELU_tanh(B_gate u + b) * (B_value u)]`.

Each output channel has its own band weights; edges are zero padded. The band-only arm replaces both transforms with identity. This is not a shared convolutional kernel or circular convolution. The transform and normalization are verified against an independent explicit matrix. Source: [Cactus HConvGLU specification](https://cactuscompute.com/blog/hconvglu).

The two compressed mixers store 13,312 parameters versus 812,890 in native HH: 98.3624% fewer mixer parameters and 74.2065% fewer whole-model parameters. Zero padding leaves 432 band slots structurally inactive. Effective mixer parameters are 12,880 for Walsh/Band versus 13,090 for dense_small. Thus the dense control has 1.67% fewer stored mixer parameters but 1.63% more effective parameters; no dummy weights conceal the mismatch.

002 corrects 001's dense-small initialization confound: all dense gate/value/output matrices use normal standard deviation 1/sqrt(fan-in), with zero gate bias, instead of PyTorch Linear defaults. Paired COG arms share bit-identical nonmixer initialization. Walsh/Band share identical band weights; cross/geo share identical learned parameters. Separate RNG namespaces stop extra module construction from altering inherited weights. Original 001 outcomes are never pooled with corrected 002 outcomes.

## Data, exposure and optimizer

- Dataset: `Salesforce/wikitext`, `wikitext-103-raw-v1`, immutable revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
- Preserve official train/validation boundaries. UTF-8 encode each row followed by a newline; sample continuous within-split windows, which can cross article boundaries. There is no fallback corpus.
- Development loader retrieves only train and validation shards. TEST is not loaded or evaluated in this campaign.
- Three independent training seeds, with paired sampled windows across arms for each seed. Record complete and consumed-prefix sample hashes, corpus hashes and exact source hashes.
- Full GPU horizon: **3,072 updates × batch 32 × 1,024 targets = 100,663,296 targets per fit**. Total planned exposure for 36 fits: 3,623,878,656 targets.
- AdamW: learning rate 0.0003, betas (0.9, 0.95), weight decay 0.1; gradient norm clipping at 1; fixed warmup and cosine decay over the full horizon. FP32 initial campaign. Any later precision or kernel change is a separately labeled experiment.
- Progress slices stop at an absolute update and resume the same optimizer, data schedule, RNG and LR horizon. They are incomplete prefixes, not independent fits or replacements for full training.
- 001's CPU screen has batch 4/context 512/1,024 updates; do not pool it with 002's GPU schedule merely because an exposure checkpoint has the same byte count.
- Full validation counts every target byte once under a fixed context-reset convention. Initial and terminal development loss, training curves and per-seed results are retained. Intermediate validation is development feedback, not protected confirmation.

Equal exposure is the primary experiment. Total parameters, FLOPs, wall time and memory differ by design. Report them, rather than describing this as compute-matched. Convergence claims require the full curves and a prospective extension with equal additional exposure if the nominal horizon remains clearly unconverged.

## Reliability and measurement

Before training: exact native source identity; independent Walsh and band forward/gradient tests; native and combined causality; full/chunk/token continuation; active slow-state and bus-boundary restoration; finite optimizer updates; interrupted versus uninterrupted training recovery.

Fail immediately on nonfinite loss or gradient norm. Atomic checkpoints contain model, optimizer, RNG, update, timing, best score, configuration, source/corpus identities and sample schedule identity. Resume rejects mismatches. Failures remain in the evidence ledger. A saved optimizer alone is not proof of working recovery.

Measure training seconds separately from validation/checkpointing. Report training peak GPU allocation separately from inference phases. Serving uses the same batch-one prompts, lengths 128/512/1024, synchronization, warmups and repetitions for every arm. Record prefill and teacher-forced cached decode separately, raw samples, dtype, framework, hardware and thread count.

State reports distinguish logical tensor bytes from deduplicated retained backing allocation. Compact cloning is an inference/session-boundary operation; do not detach training state. Report compaction cost and raw/compact continuation parity. The compressed mixer does not reduce native carried-state dimensions. Additional slow channels and bus increase state. Process RSS and allocator reserves are separate; energy savings cannot be inferred from parameter or timing reductions.

## Decision rules, fixed before 002 outcomes

For byte-language noninferiority, the target is at most **1% relative BPB degradation** versus native after full exposure. Report paired per-seed relative differences and a two-sided 95% t interval over the three seed differences (df=2); a noninferiority claim requires the upper bound below +1%. Three seeds give limited power. A nonsignificant difference does not establish equivalence.

Walsh's incremental value requires an improvement over Band on a prespecified endpoint, with uncertainty reported; smaller parameter count cannot distinguish this pair. The combined candidate must improve quality or semantic completion sufficiently to pay for its measured added cost; larger feature count is not promotion evidence. Report effect sizes and intervals for all primary contrasts, while treating the extended multi-comparison family as exploratory until a fresh confirmation panel is locked. No favorable seed selection.

Semantic qualification must freeze real fixture provenance, development/test separation, prompts, generation budgets, answer formatting and complete-family scoring before comparison. Include payload transfer, conflicting updates, query-write interference, order/scope, distractors and restoration where the task supports them. Task-specific fine-tuning, if needed, must be matched across arms and reported separately from pretraining. Exact-store/rule baselines and GRU belong in that dedicated memory/serving panel. Do not silently convert authored diagnostic fixtures into real-agent evidence.

## Execution and persistence

Use an authorized CUDA runtime. CPU numerical checks and CPU serving profiles are engineering evidence. The full campaign requires CUDA and fails instead of silently switching device. The initial live notebook is [COG Walsh 002 on MoLab](https://molab.marimo.io/notebooks/nb_Sp7mBGJvo5tVWuWsoMVwmN).

MoLab work runs as visible, interactive notebook cells. No detached worker, remote-control server or keepalive circumvention is used. Use the supported persistent cache for returned checkpoint bundles and explicit downloadable exports; ordinary files alone are not durable in new MoLab notebooks. See [MoLab storage documentation](https://marimo.io/blog/seamless-storage-in-molab). Captured job/notebook identifiers, source pins and checkpoint hashes are recorded before any optional export. Code and reviewable evidence stay on a separate draft branch; no automatic merge or public product release.
