# NEXUS-ADAPT-005: what decay actually changes

**Decision: no Nexus architecture or W-SPU promotion.** Keep fixed decay plus a 96-byte reset as a local-adaptation research control for technical text. Do not promote it as persistent factual memory, do not add learned admission, and do not change the production write policy.

## Frozen mechanistic intervention
DECAY-004 reported a 4.27% fixed-decay loss advantage over the separate GRU on four fresh technical documents, but resetting association every 96 bytes did not remove that advantage. Its decay changes both the normalized read vector and the log of the normalization mass, an input to the learned read gate. This study crosses these choices on the same three source-pinned carry384 checkpoints. A second parallel mass accumulator is used in the mixed diagnostic arms only; it is not proposed production state.

For each token, use normalized content r_c=M_c^T k / (S_c·k), where numerator M_c and normalizer S_c share the same decay. Independently select d_g=S_g·k for the learned read gate sigmoid(W[h,r_c,log d_g]+b). Old half-life 32 bytes is fixed. The GRU control is a separately trained but corresponding checkpoint, not a same-weight ablation. The 96-byte reset clears associative state only, not the GRU.

## Real held-out text
All 100 original-text DWIE test articles, 48 deterministically chosen natural CLARK-News article excerpts, and five pinned technical sources (CMake, curl, Git, Redis and SQLite). Fresh to this checkpoint family, not previously unseen by the research programme. Sample selection, exact hashes and prefix limits are preserved. Nginx README unavailable before scoring; no replacement. Total 663,511 next-byte targets per seed per arm, 1,990,533 across three seeds. No generated documents or auxiliary training. No answer or entity labels are used.

| Corpus | No decay | Gate-only decay | Content-only decay | Both decay | Both + reset96 | GRU |
|---|---:|---:|---:|---:|---:|---:|
| DWIE | 3.79279 | 3.78955 | 3.79292 | 3.78951 | 3.79391 | **3.76479** |
| CLARK News | 4.29303 | 4.28568 | 4.28435 | 4.27706 | 4.27476 | **4.26555** |
| Technical | 4.86736 | 4.85458 | 4.85463 | 4.84120 | **4.83107** | 4.90267 |
| All, byte weighted | 4.16271 | 4.15629 | 4.15760 | 4.15097 | 4.15038 | **4.14815** |

Bits per byte, lower is better. In DWIE, the read-gate change alone accounts for nearly the entire 0.00328 BPB improvement over the same-weight no-decay arm; altering content alone slightly worsened it. News and technical text benefit from both components, with small interactions. The pooled gain decomposes into +0.00511 content, +0.00643 gate, and +0.00020 interaction BPB. The descriptive 95% document-resampling interval for pooled gain is +0.00775 to +0.01592, conditional on these checkpoints and corpora; it does not measure seed or domain uncertainty. Seed 17 got worse in all three corpora. DWIE missed the declared +0.01 BPB improvement gate. The time-local technical advantage replicated directionally over the GRU but shrank to **1.25%** with full decay; clearing association every 96 bytes improved it to **1.46%**. It did not need long-term accumulation on these documents.

Forward parity versus DECAY-004 fixed and no-decay code and the original GRU is verified on authentic technical text: maximum logit difference 3.82e-6. Unequal-chunk equivalence of all four carried arms on real text was at most 2.39e-6. A separate verifier recomputed all 24 aggregate rates from 459 document/seed rows. Models were frozen; no GPU evaluation, competitive timing or hardware energy claims.

## Implication
The learned read gate confounds memory experiments whenever decay changes the scalar it sees. Future comparisons should isolate or match that signal before claiming that a better result came from forgetting. No tested result is evidence of semantic retention or factual correction on actual COG. The downstream next step remains the [pinned real-source revision benchmark](https://github.com/FPC-effortless/cdl-attention-experiment/blob/8260b2e64feef9bb0749fea6891f4b277af62ff2/research/cog-clark-intake-001/REPORT.md), not additional tuning of the byte-level control.
