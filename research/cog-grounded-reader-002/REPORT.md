# COG-GROUNDED-READER-002: evidence-grounded reading reference

The previous CLARK-News tests combined retrieval and reading and had little power to assess revision. This test isolates supplied-passage reading with real Wikipedia paragraphs and human-written [Quoref questions](https://aclanthology.org/D19-1606/). It is not a dated revision benchmark.

All 2,418 official development questions, 454 paragraphs and 268 article entries were evaluated. No held-out test was opened, no training was run and no gold answer positions or answer strings entered model inference.

Frozen [MiniLM/SQuAD2](https://huggingface.co/deepset/minilm-uncased-squad2), pinned revision and weights in manifest. Same span scoring, first window vs all windows vs authentic paragraph from a different article of near-matched token length. Official Quoref scorer, exact match and F1. One output span permitted by the head.

| Evidence/coverage | Correct | Exact match | F1 |
|---|---:|---:|---:|
| Correct paragraph, first window | 632/2418 | 26.14% | 38.21% |
| Correct paragraph, all windows | 787/2418 | 32.55% | 45.59% |
| Different article, all windows | 1/2418 | 0.04% | 0.12% |

Correct evidence increased EM by 32.51 percentage points, article-cluster paired 95% interval [29.08, 35.78]. All vs first window: +6.41 points, paired interval [4.50, 8.27].
Single-span questions: 787/2197; multi-span: 0/221. After excluding near matches against the local COG SQuAD/DWIE input copies or Quoref train, 786/2410 were correct. The screen is not a claim that public MiniLM's entire pretraining corpus was disjoint.

Reference admission (≥30% EM and ≥20-point gap over context mismatch): **PASS**. This is an unmatched reference, not a COG result and not a quality, latency or W-SPU claim.

StreamingQA alternative screen: author-valid MD5 3570fbba6e2630e0c2bff03b150f9230; none of the 9,939 valid questions are marked written. No StreamingQA evaluation labels were opened. Quoref supplies the missing human-authored supplied-evidence reading stage, not a replacement time-revision benchmark.

Next stage: re-use the frozen COG cores/readouts on this benchmark, as described in FOLLOWUP.md, before training new JEPA, memory-write or decoder variants.
