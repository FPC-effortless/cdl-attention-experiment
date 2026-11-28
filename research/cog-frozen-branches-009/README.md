# Where does a competing record spoil COG retrieval?

Earlier COG acquisition results compared models trained separately with a blank field, a third official record, or a rumor. This experiment branches identical prefix states at inference within each checkpoint and crosses all three training backgrounds with all three suffixes. It also asks both questions immediately after the prefix. The domain is short English log records with four familiar names, not open-domain factual recall.

## Checkpoints and matched native tests

We reconstructed the 27 relevant acquisition-008 checkpoints (COG, GQA and GRU; three seeds; three suffix training conditions) by deterministic replay of the original 256 updates. We required exact equality with every archived training trajectory, terminal outcome, held outcome and new-name outcome before using the resulting model. This is behavioral reproduction; the original campaign did not archive a weight digest for these models. New weight-file digests appear in the result records. All branch tests use frozen weights.

Each base history contains two authoritative records. Each of two questions is posed before and after swapping the two values. A strict success needs all four native argmax answers. After processing the shared history we either ask immediately or append one 12-byte suffix: a blank, an official record about an unqueried third person or a “Fib” about the first queried person. The suffix is identical across the two questions and the two swap variants. All 64 original held grids are used per seed, with the original sampled distractor digits. Whole-prompt versus streamed outputs are checked on the first batch for every native arm and suffix. Original same-condition held totals are checked against archive in report.py.

## Reading out the state

An offline ridge decoder is trained separately for each queried name, or as a position-informed control for each record position. Both use six fixed outer folds with counterpart histories and questions grouped together. The 72 configurations per seed comprise eight model-training and 64 held configurations. Thus the probe summary and the 64-grid native summary have different denominators. The grouped decoding split applies to the offline decoder. Some relational templates recur across folds; there is no claim about novel names. Shuffled-target results use the same split. Position-informed accuracy indicates digit availability with ideal positional information and does not establish an entity association. GRU uses its two recurrent layer states; COG uses fast, protected, continuous background and slow states. The four-byte input tail is excluded from probes. For GQA we verify exact preservation of all prefix key and value tensors across the three suffix branches.

For native grids that the blank branch solved and the factual branch lost, lost.py evaluates all four digits using out-of-fold name-informed probes. It uses both a reader fit on the same suffix type and a single reader fit on blank states and tested on a different suffix. Each model's native answers remain independent of these probes.

## Interventions and limits

After the suffix, replace one COG component with its counterpart from the matched blank branch. The retained question and both original target facts are identical. The component intervention changes the carried state, with no optimizer step or retraining. A hybrid need not be a naturally reachable state and component effects need not be additive. localize.py also substitutes only one layer's continuous background memory, or both layers, in both directions for the blank-trained COG controls. Even an intervention that restores the native answer cannot establish whether a specific physical row was overwritten or a particular query vector is wrong.

Counts across seeds reuse structural configurations. The strong blank-trained seed had already been identified in the previous campaign, and findings specific to it need independent replication. Replaying the other training conditions checks how far the result generalizes.

## Reproduction

Use CPU PyTorch, NumPy and the sibling research directories. With the ZIP of acquisition-008 measurements extracted, run for each model/seed/training condition. Make weights and results directories first.

```bash
python recover.py C 9743 delay /path/to/original/results/C-9743-delay.json weights/C-9743-delay.pt
python assay.py C 9743 delay weights/C-9743-delay.pt results/C-9743-delay.json
python lost.py .
python localize.py .
python report.py . /path/to/original/results
```

The evidence archive contains all native held predictions, probe results, intervention outcomes and weight digests. The checkpoint reconstruction procedure is included; the archive contains measurements rather than the weight tensors.

write_ablation.py runs the token-local update intervention described in RESULTS.md. It restores the previous first-layer background matrix for one byte while allowing every other state update and subsequent token to run as usual. Untouched token-by-token branches were checked against the main experiment's per-grid results.
