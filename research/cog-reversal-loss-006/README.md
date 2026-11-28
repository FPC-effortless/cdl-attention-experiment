# Does directly rewarding factual reversals improve COG?

Matched runs compare ordinary next-answer cross-entropy with the same loss plus a reversal term of weight one. Within each architecture and seed, both arms start from the same initialization and see identical prompts, labels and WikiText replay in exactly the same order. All fits use grouped, four-digit-balanced updates from COG-FACT-PAIRING-005. The comparison includes unchanged slow-state COG, GQA and GRU, each at four seeds and 256 AdamW updates. The weight was fixed before the fits.

For each grid, let m(h,q) be the correct digit's logit minus the competing digit's logit. The two histories exchange those digits and the two queries ask about different entities. For each pair of cells sharing a history or a query, average their signed margins and take softplus of the negative average. The auxiliary loss averages the four edge losses. A preference for the same digit throughout an edge cancels. The cross-entropy still scores the full vocabulary. A large margin in one cell can compensate for a weak margin in its neighbor, so the loss alone does not guarantee all four answers. The extra term changes the effective gradient scale before clipping as well as its direction.

No inference mechanism changes. The target arrangement is training metadata only. Cached training worlds are used for measurement after the last update. Each model is evaluated on all 256 previously seen grids per domain and 192 separate held grids per domain, plus the existing 64-world transfer panels and held WikiText. Train and held splits for the main grids are disjoint by canonical history. The transfer panels use a separate generator, and also vary the queried entities. Every factual training row is seen once. Pooled counts across fits reuse held examples and are descriptive.

Run from this directory with CPU PyTorch, NumPy, the sibling research modules and the pinned TRACE-007 corpus. Create the results directory first. Run each architecture C, GQA and GRU at seeds 9731, 9743, 9769 and 9791 with both weights.

```bash
python run.py C 9731 1 /path/to/trace_corpus results/C-9731-1.json
python check.py results
```

## Repetition calibration

Eight further COG fits use the first four-digit-balanced symbolic block for each seed. They repeat its eight distinct grids 64 times with final-answer cross-entropy or the same auxiliary loss, without language replay. Training duration remains 256 updates. Checkpoints are evaluated at 4, 16, 64, 128 and 256 steps, with final-update evaluation used for reporting. This control changes the number of distinct facts, the number of presentations, domain mixture and replay together compared with the main campaign. It can establish whether COG fits these examples and whether a within-control loss difference transfers to fresh symbolic grids.
