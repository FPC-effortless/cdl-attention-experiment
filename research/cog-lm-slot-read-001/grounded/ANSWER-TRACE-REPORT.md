# COG-LM-GROUNDED-001 — what the candidate learned

Forward-only CPU diagnosis of the already archived native COG checkpoint and its 360-update answer-trained candidate. The locked GPU greedy result is unchanged: both got 0/192 exactly correct. The candidate said `1977` on 113/192 supplied-evidence questions (verified against saved hashes) and gave byte-identical outputs on 142/192 questions when the original GPU evaluation supplied unrelated evidence. No new fit was run for this diagnosis.

## Evidence sensitivity vs answer fluency

| Cohort | Checkpoint | Correct-answer content bits/byte (correct text) | Advantage of correct vs wrong text (bits/byte) | Continued to newline | Typical output bytes | Exact |
|---|---|---:|---:|---:|---:|---:|
| Seen during training (96) | parent | 2.65440 | +0.00355 | 5/96 | 65.0 | 0/96 |
| Seen during training (96) | candidate | 2.07804 | +0.00407 | 64/96 | 4.0 | 0/96 |
| Seen at least twice (48) | parent | 2.78274 | +0.00412 | 0/48 | 65.0 | 0/48 |
| Seen at least twice (48) | candidate | 1.82932 | +0.00261 | 31/48 | 4.0 | 0/48 |
| Held out (192) | parent | 2.94022 | +0.01301 | 13/192 | 65.0 | 0/192 |
| Held out (192) | candidate | 2.84637 | +0.00680 | 133/192 | 4.0 | 0/192 |

Paired article-bootstrap intervals (95%, descriptive within this run):
- Held-out change in correct-answer content loss after training (candidate minus parent): -0.09385 [-0.16644, +0.01321], 9 article groups. Lower is better.
- Held-out candidate advantage of right text over wrong text: +0.00680 [+0.00064, +0.01209], 9 article groups. Higher favors reference answer bytes under true evidence.
- Change in that advantage relative to the parent: -0.00621 [-0.01281, +0.00088], 9 article groups.

Each arm uses the same real questions, the same answer bytes for scoring, the same prompt formatting, and the same amount of context. The controls substitute a same-length excerpt from a different article that lacks the canonical answer strings, or a same-length blank passage. Answer likelihood is evaluated byte by byte with the correct earlier answer bytes supplied; space/newline are scored separately. Greedy generation receives no answer bytes. Seen probes are sampled by stable question-ID hash from the actual optimizer draw; the repeated cohort overlaps the seen pool. The 192 held-out questions are the previously locked development slice, not an official test or another training run. Narrow positive evidence effects or improved reference likelihood do not establish usable grounded generation.

[Pinned answer trace](answer_trace.py) · [Prior GPU result](REPORT.md) · [Paired repair collection result](PAIR-002-COLLECTION.md)

Per-example trace SHA-256: `813ae30b780a7d73fcbd254aadfe2e2a4b323092ec0e4cb4001f49e430d07988`. Raw trace is preserved privately.

