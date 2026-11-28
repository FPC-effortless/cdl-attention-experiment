# Recombining familiar source expressions and familiar names

The preceding experiment taught native COG to handle some held fact revisions for Log/Fib. This experiment uses its varied-training checkpoints for all three seeds and does the same for GQA and GRU. All source markers used for the new revisions are different from those used to train these parents. The unchanged prefix still identifies the original records with Log. The names Ada, Ben, Cia and Dan are familiar.

Four equally wide source pairs are File/Tale, Fact/Myth, Seal/Hoax and Deed/Fibs. For each pair the first word identifies an authoritative update and the second an unreliable statement. This is a laboratory convention. The labels are short words, not sentence-level paraphrases. A success requires all four answers: updated target and preserved bystander after an authoritative edit, original target and preserved bystander after a rumor.

## Design

We use complementary checkerboard holdouts. Index the four names and the four source pairs from zero. The even fold trains when their sum is even; the odd fold trains when it is odd. Every name and source family is trained at exactly the same frequency in both folds. Each held cell consequently combines two familiar elements in a new way. The assignment concerns the person whose fact is revised; a held-out person's name may occur as the bystander in another training example. The unrestricted full-exposure control trains on all 16 cells with the same number of optimizer updates.

Within each seed, all folds and architectures use the same pool of 64 underlying episodes, balanced by target person, in the same order over eight passes. Every training episode appears eight times. Each partial fold pairs it with two source families, four times each. The full fold pairs it with all four families twice each. Each fit uses 256 AdamW updates on ordinary cross-entropy, two episodes per update. Each arm starts at its own experiment-011 varied checkpoint. Initial parent performance is measured. There are 27 fits: three architectures, three earlier seeds, three exposure patterns. The four new marker pairs were absent from earlier source-revision training; earlier generators used Log and Fib, including in the training of the upstream blank-field parent.

Each seed has 96 fresh underlying episodes (24 per target), sampled from the earlier held-fact split. Those configurations were previously evaluated, and were excluded from the prior revision training. No model or hyperparameter selection was performed on these outcomes here. Each is tested with all four families. This provides a within-model practiced versus withheld pairing comparison at fixed facts, questions, prompt length and labels. Across folds an identical test prompt can also be compared across sibling models for which its pairing had opposite exposure. This tests generalization on a bounded grid, not natural-language source understanding.

## Reproduction

Use the sibling research code, experiment-011 varied weights/results, CPU PyTorch and NumPy. Create results and weights directories. Run each arm C, GQA, GRU, seed 9731, 9743, 9769 and fold even, odd, full.

```bash
python recombine.py C 9743 even /path/to/C-9743-varied.pt /path/to/C-9743-varied.json results/C-9743-even.json
python analyze.py .
python paired.py .
python source_swap.py .
```

The analyzer verifies exposure balance, complementary missing cells, label correctness and held-prompt disjointness. All models save training and weight hashes. The raw archive includes parent predictions, final predictions for all combinations of both training and held configurations, and the summaries.

## State intervention

The first-layer background matrix is replaced immediately after the four-byte revision source word, before the revised name or new value. The donor uses identical facts and the same checkpoint. The remaining state and continuation come from the recipient. On naturally correct withheld episodes, we test same-word-family opposite-role donors and both practiced families in both roles. On failed episodes, the rescue panel requires a practiced family that naturally solves that same world's four questions. The opposite-role control must reverse both target decisions while preserving the bystander. Two eligible donors can correspond to the same recipient. All four answers must match for a recipient to count.

Of 1,031 failed withheld episodes, 84 had an eligible donor. A same-role transplant restored all four answers on 83 of those 84. A same-family opposite-role transplant reversed the target decisions in 120 of 121 originally successful episodes. These are evaluation interventions. No donor or extra input participated in training or ordinary evaluation. The experiment does not locate the fault in the 947 failures without an eligible donor.
