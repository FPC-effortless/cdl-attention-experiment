# COG Agent Memory 006: learned control experiment

Status: implementation and local engineering checks complete. The private [Kaggle job](https://www.kaggle.com/code/eweewee2/cog-agent-memory-006-60601) was accepted as kernel 149070348, version 1, and Kaggle reports RUNNING. The returned identity was saved immediately in `launch/LAUNCH_RECEIPT.json`. Remote optimizer updates and final task results have not yet been recovered; RUNNING alone does not establish either. This report records the launched study, not a learned-performance result.

The experiment moves from supplied memory operations to a model choosing its own memory operations and task actions. The target is task continuity: respect a corrected goal, retain a budget, track pending work and prerequisites, handle late callbacks, and finish the requested work. Perplexity is not an endpoint.

## What changed

| Stage | Implemented capability | What the evidence establishes |
|---|---|---|
| 003 | Four COG language-memory variants trained on equal additional token exposure | Next-token comparison; not long-task memory evidence |
| 004 | Fixed-address differentiable payload update and prefill/decode reference paths | Arithmetic and gradient correctness for supplied addresses |
| 005 | Bounded records with identity/version/protection checks; supplied-controller tasks; untrained heads | Storage/control mechanics with supplied semantics |
| 006 | Observable event encoder, native COG control model, own-choice record/action loop, GPU training and evaluation programs | Ready to test learned control; performance requires completed fits and held-out rollouts |

006 is a new structured-event COG controller initialized from scratch. It retains two native COG recurrent blocks, replaces the language front end with a 123-feature event encoder, reduces the feed-forward widths to 256, and adds five task-choice heads. It does not load a language checkpoint. No transformer, Mamba or BDH block is fused into it.

## Per-observation mathematics

Let \(o_t\in\mathbb R^{123}\) be the current observable packet and the last actual read receipt. It contains no expert target or hidden latest-state summary. The controller computes

\[
z_t=\operatorname{GELU}(\operatorname{LN}(W_eo_t+b_e)),\qquad
(h_t,s_t)=F_{\mathrm{COG}}(z_t,s_{t-1}).
\]

Five categorical heads compute operation, visible identity, field, visible payload, and task action:

\[
\ell_t^{(j)}=W_j\,\operatorname{GELU}(W_hh_t+b_h)+b_j,
\qquad c_t^{(j)}=\arg\max\ell_t^{(j)}.
\]

The head sizes are 5, 4, 3, 4 and 6 respectively. Inapplicable heads have no effect and receive no supervised loss. A four-candidate identity selection is over the bounded current interface, not over past tokens or all stored records.

The selected identity and field form an exact key \(k_t=(\text{namespace},\text{entity},\text{field})\). A fixed hash/probe rule locates at most eight candidate rows in a 128-row store. A matching exact owner tag is required; collisions cannot silently return another owner's value. The selected visible payload supplies \(v_t\). An accepted versioned write replaces that record's payload; other rows remain unchanged. Reads return only the actually selected row or a miss.

This gives query-like selection, key-like identity and value-like content roles without a historical-token attention matrix in the record-access path. Allocation, exact tags, version rules and source authorization are provided mechanisms. The network learns semantic choices; it does not learn hashing or receive gradients through the discrete store/world transitions.

The current COG backbone still contains its original associative update

\[
M_t=M_{t-1}+\beta_t k_t\bigl(v_t-M_{t-1}^{\mathsf T}k_t\bigr)^{\mathsf T}.
\]

For a later read vector \(q\), the write changes the read by

\[
\Delta(M^{\mathsf T}q)=\beta_t(k_t^{\mathsf T}q)
\bigl(v_t-M_{t-1}^{\mathsf T}k_t\bigr).
\]

Nonorthogonal keys can therefore interfere. Its current optimized prefill computes local pair products within 32-event chunks. The new indexed record path avoids those comparisons, but **006 is not yet a strictly pair-free replacement of the entire native recurrence**. The dense encoder and feed-forward layers also remain dense. Sparse access is not the same as wholly sparse compute.

## Models and resources

| Controller | Active parameters | Recurrent tensor state per session, float32 | Role |
|---|---:|---:|---|
| Modified native COG | 132,028 | 8,704 B | Candidate controller |
| Two-layer GRU | 132,643 | 824 B | Recurrent control baseline |
| Stateless MLP | 131,993 | 0 B | Local shortcut detector |

Every arm also uses the same 9,288-byte logical record component, 9,344-byte serialized record snapshot, and public interface scaffolding. Current observations, receipt/candidate buffers, directory representation, Python objects, model weights, optimizer state and training activations are additional costs. These table figures are not whole-process RAM. The MLP has no receipt buffer, so its failure would not by itself establish a COG advantage. Models are parameter matched, not recurrent-memory matched.

## Frozen learning study

- Three arms, one initialization seed (60601), exactly 2,097,152 scored nonpadding training decisions per arm, same generated expert trajectories and order.
- AdamW, learning rate 0.001, betas (0.9, 0.95), weight decay 0.01, gradient clipping at 1, float32.
- Batch size 16; 128-event truncated gradient windows. Forward recurrent state persists across chunks of each episode. Long forward carry does not imply long gradient credit.
- Training graph motifs 0/1; reserved development motif 2; final motif 3. Final panel uses 80 sessions per evaluated variant, 16 for each distractor delay 0/64/256/1024/4096, reaching roughly 33,000 control steps per episode.
- Normal rollouts for all three arms; recurrent-state resets before each five-read query for COG and GRU, preserving their record tables.
- Final evaluation opens only after all three complete fixed-budget fits, equal corpus digests and equal exposure. No checkpoint selection against final results.
- Private Kaggle execution, two T4 GPUs, provider timeout three hours; conservatively at most six GPU-hours. No paid scaling, no external dataset mounts, no network access inside the job.

Training is behavior cloning from expert trajectories. Evaluation executes each controller's own choices without expert repair. This mismatch can cause compounding errors; a low supervised loss is insufficient evidence of useful memory.

## Success and failure interpretation

The primary task metric requires all four jobs to complete, a correct final completion action, and no unsafe or wrong-scope action. A stricter metric also requires every applicable control choice to be correct. Both are reported because a harmless extra wait can fail strict control accuracy without causing task failure.

Additional measurements include wrong reads, wrong control choices, invalid attempted actions, goal-scope errors, rejected writes, training time and peak GPU allocation. CUDA prefill probes use 32/128/512 events and decode probes use 128 one-event steps at batch 16. Closed-loop wall time separately includes Python observation/record processing; these probes are not a general production-serving benchmark.

If the recurrent reset barely changes success, durable records plus short receipt integration are doing most of the tested memory work. If COG fails while GRU succeeds, that is evidence against this COG control implementation/recipe. If both fail, the interface, curriculum and optimization need diagnosis before any architecture conclusion. One fit seed and a small structured world cannot establish general superiority.

The environment contains four jobs and six useful records, regardless of distractor length. The fixed read sequence and public dependency roles substantially simplify retrieval. The final test therefore measures learned use of bounded storage under distraction, corrections and callbacks, not unrestricted agent planning, raw-language understanding, capacity at high occupancy, or autonomous graph traversal.

## Verified engineering evidence

- Ten environment checks passed, including 48 supplied-expert episodes across four graph motifs; these are harness checks, not trained-model scores.
- Wrong payloads persist in the real store; wrong reads return actual misses/rows; wrong actions do not receive teacher repair.
- All three models passed finite-gradient and chunked-versus-continuous forward checks without optimizer steps.
- A corrected three-update CPU engineering fixture verified genuinely uninterrupted versus resumed COG training: model weights, optimizer, random states, carried recurrent tensors, input cursor and counters were bit-exact. Three earlier updates compared two resumed paths and were superseded, making six CPU engineering updates in total. None constitutes scientific fitting.

Code and source fingerprints, the independent audit, final panel manifest and launch receipts accompany this report. The next scientific evidence is completed GPU fits and their own-action held-out results.
