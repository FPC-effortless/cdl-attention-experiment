# COG-UNIT-004: grounded-alias routing on molab

**Stop this text-scoring design before scaling.** The tied rank-eight scorer improved literal-name routing over the untied scorer, but neither qualified on the literal control. The delivered model did not establish grounded aliases. Replacing its learned route with the grammar-derived route restored strict answers without changes to the recurrent message transformations or readout.

Molab notebook (hosted copy in the private archive), all six fits completed on RTX PRO 6000 Blackwell Server Edition, torch 2.11.0+cu130; GPU shutdown verified. Three paired seeds, two arms, 480 updates per model, 12 five-view families per update. Tied/untied variants use the same encoder structure and rank eight. There are 8,671 parameters with a shared final head and 8,927 with separate heads.

## Strict five-view family counts

Each cell is out of 1,152 family evaluations (the same 384 families per seed). Numbers in parentheses are counts for seeds 107, 113, 127.

| Arm / inference | Literal-name control | Aliases, seen wording | Aliases, reworded | Close public names + reworded |
|---|---:|---:|---:|---:|
| Tied, hard | 119 (18,44,57) | 5 (1,2,2) | 1 (0,0,1) | 0 (0,0,0) |
| Tied, dense | 15 (2,12,1) | 7 (2,5,0) | 0 | 0 |
| Untied, hard | 1 (0,1,0) | 0 | 0 | 0 |
| Untied, dense | 0 | 0 | 0 | 0 |
| Grammar route inserted, same trained relay and readout | 1152 per arm | 1152 per arm | 1152 per arm | 1152 per arm |
| Standalone grammar-aware lookup, same raw words | 384/384 | 384/384 | 384/384 | 384/384 |
| Literal lookup, same raw words | 384/384 | 0/384 (abstains) | 0/384 (abstains) | 0/384 (abstains) |

The supervised paths are not available to the learned model at inference. The deterministic lookup/control parses the fixed synthetic grammar, is not trained, and is not evidence of general language skill. On the held-out panels, no strict families survived root-score erasure or reducing the model to two rounds. Taking a family's alias assignments and swapping only where its two names occur must flip the required answer; exploiting the bag of words cannot solve it.

For the tied system, physical leaf hits are 1,702, 659, 731, and 748 respectively out of 5,760 views per panel (29.5%, 11.4%, 12.7%, 13.0%). There was significant attrition across the three hops even for literal cases. The 90% strict and 95% leaf-route gates were not close. This experiment isolates a gap in the learned text-to-route system. It does not distinguish failures of the pooled representation, of the training signal for routing, and of the scorer.

## What the chip should and should not inherit

Medians across seeds of per-fit synchronized median latency at batch 128, milliseconds:

| Arm | Packed text to hard answer | Packed text to dense answer | Hard relay, precomputed scores | Dense relay, precomputed scores |
|---|---:|---:|---:|---:|
| Tied | 1.06658 | 1.12768 | 0.38780 | 0.45204 |
| Untied | 1.15335 | 1.22955 | 0.43512 | 0.50755 |

The precomputed timing skips the text encoder and routing scores; the packed-text timing does not include host tokenization or staging. These are measurements of this eager implementation on one GPU. Optimizing only the relay would leave most of the observed compute path intact. None of these numbers implies a useful speedup at equal task quality or a silicon win.

**Next:** make literal identity preservation a separate one-hop gate before asking a global three-hop answer loss to teach it. Compare a lexical match control, a learned token-level name matcher that preserves mention distinctions until after matching, and the current whole-phrase pooling. Give learned arms identical raw text with no name span or branch labels at evaluation. Only after literal matching clears the gate should alias statements and three-hop training be added back. Keep the score and transport stages independently measurable and don't commit hardware for the current phrase scorer.

Raw notebook JSON SHA-256: `0f63be1fc54e1b95c9ff01cff67ad793799bac44022de62663c945464246fd30`.
Source SHA-256: alias_relay.py `f6c9d815b13994a0034ac1c00bb0449a34fbfbf5ee32a251c3230b118a73d684`;
qualify.py `124824716734c11a6d216e53479693639c238f002792504b5b6a52746b29f713`.
This document transcribes the relevant verified metrics; it is not the full raw notebook JSON.
