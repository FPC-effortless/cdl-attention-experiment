# Direct training on source-sensitive factual revision

This experiment keeps each backbone unchanged and fine-tunes it on a previously missing contrast. Two authoritative records establish different codes for two people. A third line proposes a new code for one of them. With “Log” the correct response updates that person's value and retains the bystander's; with “Fib” both original values must be retained. Both people are queried under both sources, and a success requires all four unrestricted-vocabulary argmax decisions to be correct. The architectural first-layer source-blindness result from experiment 010 concerns only that layer's digit-time projections. Other state can transmit the earlier source.

## Matched protocol

All three architectures (native slow-state COG, GQA and GRU) use the three exact blank-suffix-trained parents previously tested. Within an architecture and seed, each condition starts from identical weights. The initial two-record layout, familiar names, question template and digit vocabulary match experiment 010. Fine-tuning uses ordinary full-vocabulary answer cross-entropy, 256 AdamW updates, two four-cell episodes per update, learning rate 0.0008, betas 0.9/0.95, weight decay 0.01 and gradient clipping at norm 1. No language replay or structural targets are used. All inference inputs are ordinary bytes.

For each seed, eight original parent-training configurations and 24 additional configurations supply 256 episodes (two swaps, two choices of target and two new digits per configuration). The other 40 parent-held configurations supply 320 disjoint held episodes. The small pool is a random eight-episode subset of the varied pool. Held prompts and source assignments are validated independently. Stronger or weaker transfer between small and varied also depends on exposure count.

* Varied: 256 episodes twice, with the paired source markers present.
* Small: eight episodes 64 times, with the paired source markers present.
* Masked: the same 256 episodes in the same order as the varied condition, replacing both source markers by “Tag.” The target labels are preserved and become ambiguous for that input. The practiced evaluation for this control restores the familiar markers. This is a cue-removal control, not a viable training target for strict four-cell competence.

Exact input/target, episode-order and checkpoint digests are recorded. Each fitted model sees 2,048 question sequences. The parent baseline is scored before fine-tuning on the same familiar held panel. Held tests independently vary names, source labels and the source-to-digit gap. The names are absent from fine-tuning, though the byte embeddings can of course encode them. Wording probes replace the final source labels with “Record” and “Gossip”; the names, question and authoritative prefix stay fixed. A supplemental equal-width pair uses “Doc” and “Lie.” A matched-length spacing control inserts the same 16 spaces before both source labels instead of after them. These are synthetic log fields. Performance does not establish broad natural-language understanding or permanent world knowledge.

## Frozen source swaps

For COG, we additionally run each of the nine tuned checkpoints on the two natural histories separately, carry its state, and ask both questions. Compare the first-layer key, payload and gate at the digit across sources. At the end of the history, replace the selected component with the corresponding state from the other branch before asking the same question. On strictly successful natural episodes one can then ask which swaps change the target answer in the donor direction while preserving the other fact. Such hybrids need not be naturally reachable, and interacting components need not have additive effects. For checkpoints with zero native successes, the conditional intervention has no denominator.

## Reproduction

Use CPU PyTorch, NumPy, the sibling research directories, and the hash-matched delay checkpoints from experiment 009. Create results and weights directories first. Run each arm for each seed (9731, 9743, 9769) and regime (varied, small, masked).

```bash
python fit.py C 9731 varied /path/to/C-9731-delay.pt results/C-9731-varied.json
python route.py .
python transfer.py .
python verify.py . /path/to/009/results --done
python report.py .
```

The evidence archive contains per-item predictions, hashes and intervention observations. The executable training recipe reproduces the weights from the parent checkpoints.

timing.py repeats the first-layer background swap at four points within the suffix for varied-training COG, conditioned on correct responses under both natural sources. The same marker, name, digit and query bytes that remain after the intervention are processed normally. Source swapping before the marker (identical prefix states) is a negative control. swaps.py summarizes bidirectional end-of-history interventions. The reusable COG checkpoint archive contains each of the nine state dictionaries and its SHA-256.
