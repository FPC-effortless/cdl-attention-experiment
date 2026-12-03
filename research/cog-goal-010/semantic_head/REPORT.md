# A trainable scope head for native EventCOG

The adapter makes the scores for the four public action scopes independent of their order on screen. On 32 prior decision histories, the original 006 checkpoint still chose the correct scope on 9/32 after adding the adapter. This matches the earlier canonical readout on the same histories. These weights received their original positional training. No optimizer update has been applied with the new convention.

## Operation and training

Let the four displayed candidate values be a permutation $C=(C_0,\ldots,C_3)$ of $(0,1,2,3)$. For each action event the existing model receives the canonical ascending array in the candidate feature block. Other input fields keep their observed values. The existing four-output payload head produces semantic logits $s_0,\ldots,s_3$. The supplied choice receives logit $z_i=s_{C_i}$ for position $i$. For update, read and delay events, the model receives the original candidates and returns the original positional logits.

Permuting the offered array consequently permutes only the offered payload logits at that action. The carried state and the other four decision heads have identical canonical input. With a tied maximum across different values, a caller that chooses the first display position can still break a tie by display order. This does not change logit equivariance.

For a correct displayed index $i^*$, cross-entropy on the offered logits is $-s_{C_{i^*}}+\log\sum_g e^{s_g}$. This allows the existing training loop and its original positional targets to train a score for the authorized semantic value. The controller must still learn to extract the correct scope from its history. The implementation assumes the existing task contract of four distinct numeric scope values. Call `validate_action_candidates` when accepting data from a new adapter.

## Checks on the original 006 COG checkpoint

| Check | Result |
|---|---:|
| Histories with all 24 permutations checked | 32/32 |
| Offered-logit order, other heads and carried state bitwise correct | 768/768 |
| Positional and equivalent semantic cross-entropy difference | 0 in FP64 |
| Largest absolute parameter-gradient difference | 0 across 64 participating tensors |
| Correct histories using previous canonical readout | 9/32 |
| Correct histories with this wrapper active on the entire prefix | 9/32 |
| Histories containing earlier actions in that prefix | 17/32 |
| Histories whose chosen semantic value changed after adapting the prefix | 0/32 |

Updates, reads and delay inputs with the same incoming state returned bitwise-identical logits and state in train and evaluation modes. Subsequent events can inherit state changed by an earlier action. The 32 histories are the same balanced, teacher-prefix first-eligible-start histories used for the existing permutation diagnostic. They do not constitute additional independent evidence.

## Storage and integration

The adapter shares all 132,028 trainable parameters with its native controller. Its logical neural state remains 8,704 bytes per FP32 stream. It adds one 64-byte FP32 constant shared across streams and introduces tensor indexing and temporary allocations. For example, the general vectorized path constructs a canonical-input tensor of 492 bytes per batch/event in FP32, plus selected candidate features and a four-index gather tensor. Peak training memory and serving throughput for this wrapper are unmeasured.

Construct `SemanticScopeCOG(native)` before training and pass the original loss the returned positional logits. Restore native checkpoints into the original controller before wrapping it. For adapter-trained checkpoints, reconstruct the wrapper on load to match its module names. The static canonical array is reconstructed on initialization. The change reuses the native COG recurrence and all existing target heads.

Use `check.py` with the restored 006/008 environment and the original COG checkpoint to reproduce the run. `CHECKS.json` includes the raw semantic logits, per-history target and decisions, checkpoint and module hashes. Model module SHA-256 is `e120e5c39fcf7dfab36d0dd88fa6093c1518b63440d72a3c299174ace28ee183`.
