# What happens when the four action candidates change places?

On each of 32 fresh decision histories, the revised COG chose the fourth position for every ordering of the four allowed scope values. Both GRU checkpoints chose the third position throughout. Original COG selected the same position across all orderings on 31 of 32 histories. All four models correctly selected the action "start" on every ordering. Their choices of which scope to apply to that action were usually determined by position.

| Controller or rule | Correct scope across 768 cases | Histories choosing the same position for all 24 orders | Histories choosing the correct semantic value for all 24 orders |
|---|---:|---:|---:|
| Original COG | 197 (25.65%) | 31/32 | 0/32 |
| Revised COG | 192 (25.00%) | 32/32 | 0/32 |
| Original GRU | 192 (25.00%) | 32/32 | 0/32 |
| Revised GRU | 192 (25.00%) | 32/32 | 0/32 |
| Always choose the fourth position | 192 (25.00%) | 32/32 | 0/32 |
| Match the latest delivered policy receipt to the visible candidates | 768 (100%) | 0/32 | 32/32 |

For each history, each of the four possible goal values occurs in each position six times across the 24 orders. Any policy that ignores candidate ordering and fixes a position for that history therefore gets exactly six correct answers. Original COG chose position four on 753 cases and position one on the other 15. In a random pair of distinct orderings of the same history, it retained the same semantic value on 1,942 of 8,832 pairs (21.99%). The fixed-position rule achieves 1,920 of 8,832 (21.74%). The receipt matcher retains the same value on every pair.

## Generation and controls

Each history ends at the first eligible job start in a fresh family-3, zero-delay environment. The seed scan starts at 610300000 and retains the first eight histories for each initial goal scope, giving 32 histories. All preceding actions and record operations follow the teacher's policy. The model consumes the resulting observable events and receipts, including the successful policy read. The controlled test varies the four action candidates while holding every preceding event, the carried state, and all other current-observation features fixed. Each model supplies its own action and payload choices at the probe. This diagnostic evaluates use of an available scope at the initial start. Goal revisions, unassisted store use, long retention and whole-session success require separate tests.

The matcher gets its goal from the latest visible successful policy receipt, which arrived four transitions before action. The read protocol and teacher's choices deliver that receipt. The environment's hidden target is used to select eligible starts, balance the panel and score predictions. The rule computes its choice from observable inputs.

The intervention uses all 24 semantic permutations for every history. The model processes the prefix once, then receives 24 copies of the same carried state. Rechecking the original candidate order in a separate batch of one reproduced all five heads' decisions on all 128 model/history combinations. The largest logit difference was 0.00000763. All 32 histories and encoded candidate fixtures have matching digests across the four models. The 768 orderings per model reuse 32 histories. Treating them as 768 independently sampled histories would overstate the evidence.

## Reproduce

Run `candidate_order.py` with the restored original 006/008 sources and PyTorch on the CPU. Run `verify.py` to recompute correctness, slot histograms, semantic pair consistency, and cross-model input equality from `results.json`. The file includes all raw payload logits and candidate orderings, the seed and target of each decision, the predictions and checkpoint identities. The report uses “history” for one of the 32 environments. The legacy-style summary key `history_count` in the raw output counts individual order cases (768).
