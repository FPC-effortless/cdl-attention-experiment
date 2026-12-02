> **Final results available:** all four matched fits completed. Independent memory reads and pair comparisons are effectively tied; pair comparisons cost more. See [the completed study and diagnostics](COG_Memory_Comparison_003_Final_Report.md). The text below preserves the implementation and submission record.

# Native COG memory comparison: implemented, checked, trained study submitted

**The attached proposal is implemented as a native COG read extension.** It constructs four simultaneous views of the existing fixed memory, compares directed pairs, and feeds the result into the existing prediction path. It adds no token-history cache or external sequence block. Correctness and initialization compatibility pass. It has a measurable runtime and training-memory cost; learned quality benefit remains unknown while the submitted Kaggle study is pending results.

Automatic approval review initially blocked the private external submission before it reached Kaggle. The user then explicitly approved the concrete job. It was submitted once as [Kaggle version 1](https://www.kaggle.com/code/eweewee2/cog-native-memory-compare-003-9401), kernel ID148964535, with no API error or invalid sources. The API receipt was saved before polling, and the provider subsequently reported RUNNING. Provider status alone does not establish that the CUDA gate passed or optimizer updates began. This report does not treat readiness, initialization equality or a few engineering updates as evidence of improved language or reasoning.

Subsequent live logs showed pinned tokenizer installation. In the frozen driver, that operation is reached only after runtime, checkpoint and CUDA-preflight gates return successfully; passing those gates is therefore supported by control-flow inference. Their JSON proof and any optimizer-step receipts were not yet available from the provider output listing at the recorded observation. Training quality results remain pending.

## Implemented operations

Each of the two existing HH blocks keeps its original fast state, 8x8 direct slots and 24x32 associative matrix. From the current normalized input and fast recurrent vector, a learned 32-feature context generates two associative queries and two differentiable direct-slot address distributions. Slot payloads are projected from eight features to 32, producing a temporary four-row table B in R^(4x32). Both memory banks can reach this new path simultaneously; original write equations and original role-gated read path remain intact.

For a selected directed pair, the implemented comparator is:

\[
e_{ij}=\phi([b_i;b_j;b_i-b_j;b_i\odot b_j;c;\tau_i;\tau_j]).
\]

The shared network maps 168 inputs to 32 hidden features with GELU, then to a 32-feature relation vector. Twelve non-self directed pairs are available. A separate four-edge cycle variant computes only its four selected pairs; it does not compute all twelve and mask afterward. The new residual is:

\[
\Delta h=U\operatorname{vec}(B)+V\operatorname{mean}_{(i,j)\in\mathcal E}e_{ij}.
\]

It is added after the existing memory mix and before that block's existing normalized FFN. U and V start at zero. The original prediction function is therefore preserved mathematically at initialization; numerical checkpoint checks verify the actual implementation. The new reads never feed this same layer's current-token write coefficients. Later layers can receive changed inputs after the extension learns, as in an ordinary stacked model.

The additional query/comparator internals initially have zero task gradient through zero output heads. Tests verify that output heads have usable gradients and that internal gradients become nonzero when those heads are opened. The whole branch is not initialized to zero.

## Causal multi-read execution

The implementation shares one write solve across the original associative query and two additional queries. Within a chunk with incoming state M0, corrections satisfy:

\[
e_t=\beta_t\left(v_t-k_t^T M_0-\sum_{s<t}(k_t^Tk_s)e_s\right),
\]

and each inclusive read is:

\[
b_{t,j}=q_{t,j}^TM_0+\sum_{s\le t}(q_{t,j}^Tk_s)e_s.
\]

The time/time coefficient matrix is lower triangular. The query dimension is kept separate, avoiding an incorrect mask over query/time axes. This produces the correct M_t read without materializing a full associative matrix for every token. Direct-slot reads use the source's causal slot sequence.

Adding queries does not change the write solve or final matrix for fixed inputs. Seven multiread tests covered native shapes, sixteen forward/gradient cases, streaming, causality and finite differences. Maximum recorded FP32 output error versus a serial reference was 2.09e-7, with gradient error 3.81e-6; final state matched the source bitwise in the checked original-query cases.

## Controls and parameter accounting

The code supports eight native configurations, so improvements need not be attributed to comparisons merely because more reads or parameters were added.

| Configuration | Allocated parameters | Purpose |
|---|---:|---|
| Original COG | 3,745,866 | Existing trained reference |
| Joint canonical reads | 3,754,058 | Access to slot and associative outputs together |
| Four reads, mean pooling | 3,762,954 | Additional reads with immediate linear pooling |
| Four reads, flattened linear output | 3,775,242 | Preserve ordered raw contents without new nonlinear comparisons |
| Independent processing of each row | 3,785,898 | Additional rowwise nonlinear computation |
| Directed comparisons, twelve or four pairs | 3,792,298 | Explicit cross-row computation |
| Wider existing COG FFNs | 3,792,306 | Added-capacity control, only eight parameters above the pair model |

The pair extension adds 46,432 parameters across the model, about 1.24%. These native controls do not replace the attachment's requested optimized-attention and GRU reference study; those broader comparisons remain pending. The initial trained experiment uses four of these native arms because the observed quota does not support the entire proposed 24-fit campaign.

## State and activation memory

Persistent logical state remains **8,736 FP32/int64 bytes per sequence**, unchanged. The prior compact-state handoff remains applicable and no larger memory bank is introduced. The temporary four-read table itself is 512 bytes per layer per token in FP32; that is not the total workspace or training allocation.

Measured unique tensor backing storage saved for backward at the end of a 128-token backbone forward, excluding parameters, buffers and input storage:

| Configuration | Saved tensor storage |
|---|---:|
| Original | 6,964,768 B |
| Independent rows | 8,132,128 B |
| Twelve pairs, concatenated projection | 11,228,704 B |
| Twelve pairs, factorized projection | **9,573,920 B** |
| Four-edge cycle, factorized projection | 8,263,200 B |

Even the factorized twelve-pair version uses **37.5% more** of this backbone saved-tensor metric than original COG. It is not a zero-cost expression of more capability. These figures are not full-vocabulary training peak, process RSS or GPU peak measurements.

## Algebraic reduction of comparison cost

For first-layer weight blocks A, B, D, P, C and tag maps, the concatenated projection is exactly:

\[
(A+D)b_i+(B-D)b_j+P(b_i\odot b_j)+Cc+T_i\tau_i+T_j\tau_j+\text{bias}.
\]

The factorized implementation computes row, context and tag projections before pair gathering; only the product projection remains per pair. It avoids materializing twelve 168-feature concatenated inputs. First-projection MACs fall from 64,512 to 22,528 for twelve pairs, with unchanged weights and function. Three independent factorization tests passed with opened heads, including all parameter gradients; maximum FP32 output discrepancy was 5.96e-8 and parameter-gradient discrepancy 1.91e-6.

Factorization helps some measured workloads, but adds separate small operations that can hurt decode. Both execution forms remain available under the same parameter layout. The prepared training study uses factorization for its lower measured saved-tensor storage and training cost; this is not a GPU-speed claim.

## Measured local CPU costs

Single-thread FP32 eager execution; randomized configuration order, five warmups, 31 timing rounds for prefill, 61 for decode and 21 for full forward/backward. Serving prefill projects only the final hidden vector into the vocabulary. Raw samples and hardware identity are preserved.

| Workload | Original | Independent rows | Twelve pairs, factorized |
|---|---:|---:|---:|
| 128-token prefill | 5.794 ms | 6.968 ms | 7.561 ms |
| 512-token prefill | 16.442 ms | 19.988 ms | 21.392 ms |
| One-token decode | 1.958 ms | 2.431 ms | 2.642 ms |
| Full forward/backward, batch 2x32 | 50.129 ms | 52.962 ms | 53.890 ms |

The factorized pair model is roughly 30% slower for 512-token prefill and 35% slower for decode on this host. The concatenated pair implementation decoded in 2.524 ms, but retained more training tensors. The wider control decoded in 1.954 ms in this run. A quality gain must justify these costs; no speed advantage is claimed.

## What the quality checks establish

On the exact previously used 192-story development panel, both original COG and the zero-initialized factorized-pair model scored **2.50170828 nats/token** over 24,576 targets. This verifies an undamaged starting point. It does not demonstrate a learned gain, because the new output projections are zero.

Full-model checks also exercised nonzero heads: streamed chunks, causality, carried state, finite gradients and the zero-endpoint source-backbone gradients all passed within declared floating-point tolerances. The corrected training harness passed a real-data restart test: three uninterrupted optimizer steps exactly matched two steps plus restart plus one in model weights, optimizer state, RNG and loss traces. Those six cumulative engineering updates were performed in isolated temporary outputs and are never reused as scientific initializations.

## Submitted trained comparison and execution boundary

The exact original training tape has been rebuilt and verified: 924,588,878 bytes, 462,294,438 prediction targets, SHA-256 `6f77f51e4a9f1bbfe1a9ee43c57af97ad5e7f3a819a2ed324510f5ce63894915`. Raw source, tokenizer, development/final arrays and byte-identical manifest hashes match the archived checkpoint. Training data is no longer the blocker.

The concrete prepared first study is:

- **Four arms:** original, independent rows, directed twelve-pair comparisons, parameter-matched wider COG.
- **33,554,432 additional targets per arm:** 8,192 optimizer steps, batch 32, context 128, same shuffled data order and continuation seed 9401.
- **Common pretrained seed-8242 checkpoint:** already exposed to 115,576,832 targets. This is one continuation-seed study, not independent pretraining seeds or the full 24-fit campaign.
- **Fresh matched AdamW recipe:** all parameters train, peak LR 3e-4, two-percent warmup, cosine decay to 3e-5, fixed gradient clipping and unchanged training-window resets.
- **One new private Kaggle kernel with two T4 workers:** stage-interleaved at 2,048-step boundaries; hard provider wall cap 4.5 hours, conservatively at most nine GPU-hours. No paid capacity or unrelated jobs.
- **Evidence:** mandatory CUDA correctness gate before training; source/config/data hashes; atomic resumable checkpoints; retained 1,024-step milestones; accurate incomplete status if the time cap stops the job early.
- **Evaluation:** development monitoring without adaptive model selection. A separately prepared final evaluator opens the reserved 384-story panel only after all four arms complete the declared matched budget. If the job stops early, incomplete fits are not called complete and the final panel remains closed.

The provider's duration JSON initially hid whole days; numeric `total_seconds()` receipts corrected the available quota to approximately 11.17 GPU-hours at inspection. The incorrect interpretation and its correction are retained. Availability must be rechecked before an approved submission.

**The authorized job is submitted once as version1.** The earlier automatic-review rejection, explicit approval resolution, fresh quota check, submission attempt and API response are retained separately in `launch/`. No alternate submission route was used. Actual training steps and exposure must be established from fit receipts or logs, not from the provider accepting or starting the kernel. The frozen submitted run SHA-256 is `3df2b81a1202614a947c888b7659adc9e149a819d86dfcbab51e013032cfc3ce`.

## Remaining scientific limits

Comparisons cannot reconstruct facts already lost through memory interference. Multiple queries need not retrieve distinct useful memories. The existing COG FFN is already nonlinear, so this explicit structure does not by itself prove a strictly larger useful function class at a matched budget.

The all-pairs sum is invariant to reordering its edge list. Simply shuffling pair order is therefore not a valid relationship-destruction test. The rowwise and wider controls are necessary, and future relational evaluations should use binding/composition tasks plus an intervention that genuinely changes which information interacts while preserving the raw-content path. The four-edge cycle offers a degree-preserving rewiring diagnostic that the complete twelve-edge graph cannot provide by mere edge reordering.

Until the trained results are available, the supported conclusion is: **the proposed bounded native comparison operation works as specified, starts without damaging the checkpoint, and has quantified overhead. Whether it improves prediction enough to justify that overhead remains unmeasured.**
