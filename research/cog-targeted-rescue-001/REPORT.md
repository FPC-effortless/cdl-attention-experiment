# COG targeted rescue: verified routing failure, a narrow learned readout, and a compact reference

December 10, 2026 · COG-TARGETED-RESCUE-001

**The checkpoint-backed experiment is complete. Original COG's protected-memory address head has an input limitation that additional training alone cannot remove at the annotated positions. Contextual COG avoids that structural limitation, but these trained checkpoints still fail to bind and retrieve information reliably. One contextual checkpoint can correctly decode permission information when its memory writes and reads are repaired experimentally.**

I recovered and verified all nine original terminal checkpoints and nine evaluation archives from REPAIR-009 downstream, then ran new neural inference. I also implemented one checkpoint-compatible contextual COG reference with compact session state. This is an engineering baseline, not a semantically qualified model or an integration of every later COG variant.

## What was actually executed

- Original source: `c309d970e82ec2e18f14da0d0fd4649b909d049d`; original run `46102495624`.
- Architectures: U, U_ctx and A0; seeds 9001, 9011 and 9029.
- All 18 archive digests verified. Terminal weight files, evaluation checkpoint identities, source locks and development-corpus identities verified.
- Full historical audit: 2,304 matched seed/episode groups across the three architectures, reproducing the supplied 0 / 4 / 57 complete-pair totals.
- New primary replay: first four episode indices from each task × history-length × template cell, fixed before inference. This gives 288 matched seed/episode groups, 864 model-pairs and 1,728 native answer endpoints.
- **Every sampled native prediction matched its original stored prediction.** All nine no-op intervention preflights had exactly zero logit difference.
- Adaptive final-read supplement: 576 COG model-pairs. Native replay and query-splitting checks had zero prediction mismatches.
- Further adaptive permission trace: 24 pairs from U_ctx seed 9029, selected because the final-read supplement showed a usable permission readout.
- CPU inference only. No new training, paid compute, protected TEST evaluation, merge or deployment.

## 1. A controller cannot infer a missing identity from five bytes

Original U's protected-memory role, address and payload signals come from five consecutive byte embeddings. Its recurrent/background states do not feed that address head. At many record endings, the last five bytes contain a code and punctuation but no name. Different required identities therefore receive identical address-head inputs.

The exact finite-panel ceiling for a deterministic suffix-only address predictor is computed by grouping examples by suffix and taking the most frequent required address within each group. Each trained seed is allowed its own optimal mapping.

| Annotated position | Observations | Maximum correct addresses | Accuracy ceiling |
|---|---:|---:|---:|
| Record writes | 28,800 | 4,741 | 16.46% |
| Final questions | 4,608 | 1,598 | 34.68% |

These are bounds on this routing interface at these annotated positions. They are **not** bounds on complete-model answer accuracy: the model can use background/recurrent computation or other write positions. They do not apply to contextual COG or automatically to later COG versions.

The contextual router has sufficient input access to avoid this particular limitation. Nevertheless, in the full original evaluation, its learned final read role and address were both correct on only 402/4,608 endpoints (8.72%). Original U achieved 395/4,608 (8.57%). Context access alone did not make the controller competent under this training recipe.

## 2. Fixing the question address alone does not solve the problem

Complete counterfactual pairs correct, out of **288 per architecture** on the fixed primary sample. Both answers must be correct; ordinary unrestricted 256-byte argmax is used.

| Intervention | Original U | Contextual U |
|---|---:|---:|
| Unchanged checkpoint | 0 | 0 |
| Correct final read role and address | 0 | 0 |
| Correct record write role/address and final read role/address | 1 | 3 |
| Also correct record payload labels | 1 | 25 |

The Transformer achieved 6/288 native complete pairs in the same sample. This subset does not contain contextual U's four native successes from the full historical evaluation; the smaller counts are not replay regressions.

All corrected routes and payloads above use labels. They are privileged diagnostic interventions, not learned model capability. The large additional effect of correcting payloads means that address correction alone is an incomplete repair.

Swapping the semantic target rows changed **zero native answer endpoints** in either COG architecture on this sample. Swapping other protected rows changed 15 endpoints in U and 14 in U_ctx. This is consistent with incorrect slot use, but absent or equal target-row contents can also explain insensitivity. It does not independently prove successful retention. Whole-state swaps reproduced reversed predictions and remain consistency controls; accidentally correct recipient answers after a swap are not additional semantic evidence. A0's protected-memory removal control was exactly unchanged.

## 3. A usable permission readout exists in one contextual checkpoint

The adaptive supplement inserted each layer's own correct payload-codebook vector into the appropriate protected row immediately before the final question token, then forced the correct read role and address. This bypasses earlier encoding, retention and intervening question writes.

| Final-read condition | Original U, /288 | Contextual U, /288 |
|---|---:|---:|
| Correct payload, natural routing | 1 | 2 |
| Correct payload and corrected routing | 1 | 27 |
| Wrong payload and corrected routing | 0 | 0 |
| Correct payload in an irrelevant row, corrected routing | 0 | 0 |

Contextual U's 27 successes break down as **1, 1 and 25 across the three seeds**. In seed 9029, 24 of the 25 are permission pairs: all sampled seen/held permission cases at 768, 2,048 and 8,192 bytes. The remaining success is factual recall.

This establishes a narrow positive control inside COG: that checkpoint's downstream computation can produce the correct permission answers when supplied with the right memory content and read control. It does not establish generally competent decoding. The inserted codebook states are idealized and can be outside the distribution encountered during training; failure of other cases cannot prove that every possible representation or reader would fail.

## 4. Trace of the remaining permission failures

This further adaptive, outcome-selected panel uses only U_ctx seed 9029's 24 permission pairs. Every condition below supplies the correct final read role/address.

| Condition | Complete pairs correct | Answer endpoints correct |
|---|---:|---:|
| Natural record writes | 0/24 | 24/48 |
| Correct record write role/address/payload | 22/24 | 46/48 |
| Correct writes plus guard against unlabelled protected writes | 24/24 | 48/48 |

After the target record, four answer histories contained another write to the target protected slot. No query-time overwrite was observed in this selected panel. With corrected record writes, 88/96 layer/endpoint target rows had the correct nearest code before the query; the guarded condition had 96/96.

The diagnostic guard changes unlabelled write/delete roles to the background role. It therefore changes other internal computation as well as preventing slot overwrite. This is **not a perfectly isolated write-gate intervention**, and it uses privileged knowledge of annotated record positions. The result supports testing learned selective write protection; it does not supply such a learned gate or authorize its promotion.

## 5. One operational reference and a verified storage repair

`reference.py` provides a single contextual U reference profile with its existing protected slots, delta background memory, fast recurrence, temporal side states, contextual controller and tied byte decoder. It preserves checkpoint parameters and offers checkpoint-bound session snapshots. No oracle path exists in this wrapper.

I found that carried-state tensor views retained complete scan buffers. Cloning only the carried tensors releases those oversized backing allocations.

| Architecture, batch 1, CPU FP32 | Logical carried tensor bytes | Original backing storage | Compact backing storage |
|---|---:|---:|---:|
| U | 3,232 | 75,808 | 3,232 |
| U_ctx | 3,488 | 92,192 | 3,488 |
| A0, 768-byte prefix | 786,464 | 786,464 | 786,464 |
| A0, 8,192-byte prefix | 8,388,640 | 8,388,640 | 8,388,640 |

U and U_ctx retained the same measured amounts at 768 and 8,192 bytes. These figures exclude model weights, allocator reservations, transient peak memory and training graphs. They are not quality-matched efficiency results.

All three contextual checkpoints produced **bit-for-bit identical tested prefix and pause/restore continuation logits** through the compact wrapper. Tests used separately constructed model instances in the same process, checked snapshot ownership and rejected mismatched checkpoint identities. Four independent coordinate/isolation tests for state interventions also passed. Cloning cost and serving throughput were not benchmarked.

## Architectural decision

Use the contextual U wrapper as a stable, checkpoint-compatible **engineering reference** for this research branch. Keep its memory mechanisms available for controlled ablation. Do not present it as the final all-variants unified architecture, a qualified release, or proof that every retained component is necessary.

The next learned repair needs to address the complete path: contextual identity binding, payload encoding, controlled writing, and correct reading. A question-address-only repair is insufficient on this panel. The guarded permission result gives a concrete positive control against which a learned controller can be tested. It must learn from text without receiving the diagnostic labels at inference, retain ordinary language capability, and generalize across seeds and unused examples.

## Limits and accounting

Only three independent training seeds; finite eight-name tasks; historical development episodes and overlapping identities; adaptive supplements explicitly separated; idealized label/codebook interventions; no new training, independent reproduction, full language-retention replay or scaling validation. The two COG native baselines remain incompetent on the primary sample. The original terminal qualification failures remain in force. Submission decision remains no-go.

The nine primary inference jobs and six final-read jobs consumed 8,124.04 process CPU seconds in total. Their summed wall times were 2,827.52 seconds; jobs overlapped, so this is not elapsed campaign time. The selected permission trace took 27.54 wall seconds. Retrieval, historical audit, storage tests and packaging are excluded from those totals. New credited training fits: zero.

The original terminal and evaluation archives are preserved together in a verified private originals bundle. The evidence package includes per-episode intervention outputs, original source snapshots, checksums, tests, runtime logs and restoration instructions. Public research publication contains code and aggregate findings; original private weights, prediction records and corpus bytes are excluded.

## Primary sources

- [Original model implementation](https://github.com/FPC-effortless/cdl-attention-experiment/blob/c309d970e82ec2e18f14da0d0fd4649b909d049d/research/math-repair-009/model.py)
- [Original downstream model and evaluator](https://github.com/FPC-effortless/cdl-attention-experiment/blob/c309d970e82ec2e18f14da0d0fd4649b909d049d/research/math-repair-009-downstream/downstream.py)
- [Frozen downstream protocol](https://github.com/FPC-effortless/cdl-attention-experiment/blob/c309d970e82ec2e18f14da0d0fd4649b909d049d/research/math-repair-009-downstream/PROTOCOL.md)
- [Original workflow run](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46102495624)
