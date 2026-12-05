# COG-SEMANTIC-002: Matched competing-event write pilot

Twelve fits completed, four model conditions across three seeds, on a Molab RTX PRO 6000 Blackwell Server Edition. Each fit ran 420 updates. The platform dashboard confirmed shutdown. This is a distinct experiment from the separate nine-fit CPU role-selection pilot and the 12-fit single-event SEMANTIC-001 GPU study.

| Encoder and scoring | Seen frame | Held-out status frame | Held-out frame and transfer form | B1 latency, median across seeds |
|---|---:|---:|---:|---:|
| Local, global scoring | 0/1,152 | 0/1,152 | 0/1,152 | 0.550 ms |
| Local, joint scoring within each clause | 1,152/1,152 | 1,152/1,152 | 1,152/1,152 | 0.763 ms |
| Narrow attention, global scoring | 149/1,152 | 0/1,152 | 0/1,152 | 0.661 ms |
| Narrow attention, joint scoring within each clause | 768/1,152 | 45/1,152 | 45/1,152 | 0.876 ms |

A family passes only if every one of six variations produces the correct complete memory state. The same 384 evaluation families per panel are reused across the three training seeds; totals are family-seed observations, not 1,152 independent families. The local joint model passed the swapped-assertion, paraphrase and abstention checks in all three seeds and showed zero cross-clause tuples or collateral writes across the three tested panels. The no-confirmation control passed for every arm; by itself it does not distinguish the architectures. One attention-plus-clause seed scored 45/384 on the hardest panel, the other two 0/384.

The controlled local comparison held the exact matcher, writer, encoder parameter count (9,029), training data and budget fixed. The change was scoring the object, operation and person within the same punctuation-delimited group, rather than scoring across the whole sentence. Narrow attention arms each had 9,157 parameters. None received the correct clause or roles. Both encoders still saw word sequences, but this experiment supplied boundaries and exact identity matching as shared engineering assumptions. It did not test learned boundary discovery, free-form factivity, full Native HH integration or competitive Transformer scaling. The narrow attention arms were not independently tuned. Semantics were limited to the synthetic completed versus proposed transfer task.

Batch-one prepared-input latency rose roughly 39% against the local global control. The timings include forward and the exact writer, not tokenization, matching, or hardware energy. This result supports keeping the parts of a write together; it does not support extrapolating a general speed win. Next discriminator: replace explicit separators with pairs of unpunctuated, embedded or quoted events, isolate learned grouping from the writer, and include a tuned attention baseline.

The accompanying JSON transcribes observed per-seed strict counts, pair controls and rounded medians. Browser export exposed the original raw metrics but did not deliver a local download, so the raw repeated timing array and original file are not included. Source versions match notebook hashes. Replay: `python clauses.py` for preflight, then call `clauses.run()` in a CUDA/PyTorch environment.
