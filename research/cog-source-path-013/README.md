# COG source and fact trace, experiment 013

Six frozen COG checkpoints from experiment 012 (three seeds, two complementary exposure folds) answer the same fresh episodes. The replay asserts exact four-answer agreement with the archived whole-prompt predictions. A strict pass requires correct target and bystander answers after both source roles. The unresolved subset contains 947 withheld failures where neither practiced source family was strictly correct on those same facts. The same underlying facts are reused across families and folds. Counts describe episode evaluations.

## Measurements

The source contrast is the trusted state minus the rumor state in the first-layer background matrix, with all other prompt text held fixed. For each test family, a reference direction averages the contrasts from the other three families on practiced training configurations. Positive cosine is a paired orientation measure. It does not establish a single-prompt classifier or causal use. Compute it after the four-letter marker and after the revised record. 

For each target query record the native logit for the new digit minus the native logit for the old digit under each source. A positive difference between these margins indicates movement in the expected direction. Correct two-digit ranking requires positive trusted margin and negative rumor margin. The ordinary top prediction also competes against all other tokens. The shorter, pre-revision branch asks both questions using the model's own output head. It removes the revision and changes prompt length.

The separate offline reader fits ridge classifiers on first-layer background states before the revision, one classifier per queried name. Deduplicate original two-record prefixes and verify training and held prefixes are disjoint. Shuffled controls permute labels within each name on the training split 99 times. Correct recovery requires both original digits. This reader is only a measurement, with the name supplied as the choice of classifier. It is never connected to model predictions.

The two archived depth controls are seed 9769's BALANCE 384-step matched-data COG checkpoints at 1,077,494 and 9,999,932 parameters. Both see identical test inputs, with no source-revision fine-tuning. The 10M checkpoint uses 22 layers at fixed embedding width. The separate 8.8M width protocol, its comparator and original MQAR workload are outside this depth control.

## Reproduction

Use CPU PyTorch and NumPy with the sibling experiment 012 code and dependencies on its Python path. Set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. Set PREV to the experiment 012 directory containing results and weights. Create a results directory in this experiment's directory, then run the following commands from it.

```bash
for seed in 9731 9743 9769; do
  for fold in even odd; do
    python trace_path.py "$seed" "$fold" "$PREV" "results/$seed-$fold.json"
  done
done
for size in 1m 10m; do
  python trace_path.py 9769 even "$ARCHIVES/$size-C-9769.zip" "results/depth-$size.json" "$size"
done
python summarize_path.py .
python originals.py "$PREV" .
```

The evidence archive includes all per-episode measurements, probe controls, checkpoint hashes, and aggregate counts.
