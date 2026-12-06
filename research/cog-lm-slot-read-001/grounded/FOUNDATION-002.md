# COG-LM-FOUNDATION-002

Continue the existing 17M native COG and matched cached-attention Transformer from the exact optimizer and model states of [FOUNDATION-001](FOUNDATION-FINAL.md). Both architectures, tokenizer (bytes), data split, batch of eight and window of 512 bytes remain unchanged. This is supervised next-byte prediction on real WikiText-103 articles, not SQuAD fine-tuning or a new memory component.

Both arms receive 2,400 additional optimizer steps, with 9,830,400 next-byte targets per model, from 19,200 distinct (article, byte-offset) draws. The draw does not repeat an exact training window start from the original 1,200 steps or the +1,800 continuation. Nearby windows can overlap. Verified locally: 28,569 eligible training articles; deterministic draw SHA-256 e70942ac329ad1c3af85f3c5877a7100c32f6005a26321baf9f8f3e8acc8fea1. Retain each arm's AdamW moments; schedule 8e-5 declining to 4e-5 without restarting at the higher learning rate. Measurements at +300, +900, +1,600 and +2,400 use the same fixed 60 development articles and checkpoint definitions as the earlier continuation. Equal targets and updates do not mean equal training wall time.

[Runner](https://github.com/FPC-effortless/cdl-attention-experiment/blob/b45bd52302cb19e44a2dd569e78b82945be6b321/research/cog-lm-slot-read-001/grounded/foundation_next.py) SHA-256 ebdf2b0c332e2e58c123edb1f77f7408e513cf9415092dd1d268db8ff94df2cf. The fixed 32-byte exact continuation metric from earlier reports is only a strict diagnostic; it is not evidence of fluent generation or context binding.

**Generation decision:** Test final weights separately on fresh real passages with the corrected natural word boundary, genuine versus length-matched unrelated earlier text, and an independently capable positive control. Freeze that panel before scoring the new pair. Do not claim improved context memory from a lower language-model loss alone. Checkpoints and per-case receipts stay owner-only. No published weights or model architecture change.

## First paired GPU checkpoint

Both arms completed +300 optimizer updates on the RTX PRO 6000, with the correct saved input states and identical sampled windows. COG improved from 1.754963 to **1.748822** bits/byte; attention improved from 1.782704 to **1.773917** on the same 60 development articles. Both remained 0/60 on exact 32-byte continuation. The lower losses support continuing the bounded run, not a binding or generation claim. The archived paired score ZIP checksum is `6ab2ee5942b985665145f3bbd198ee95505a2bd3ac4c9c4957b597639ee960d1`. Three further paired checkpoints are reported below.

## Fresh natural-generation panel locked before scoring

[Deterministic panel builder](https://github.com/FPC-effortless/cdl-attention-experiment/blob/56482c9dc705f82f2ef5b33ca89f2636837e6990/research/cog-lm-slot-read-001/grounded/fresh_boundary_panel.py) identifies 256 unused LAMBADA development excerpts. It excludes all previous 256 cases and any shared 13-word sequence with those cases or the exact WikiText training corpus; 2,721 candidate passages made it through prior-panel screening, and the train scan rejected zero. No claim of book-level deduplication or of no overlap with public references’ pretraining. The original ending word is repeated earlier, not in the last 96 bytes. Shift one original trailing space into the target as in EVIDENCE-002; all conditions share the final 95-byte suffix after alignment (or the local condition is precisely that suffix). Full and unrelated conditions are equal-length. Ordered case IDs SHA-256 `cf5d3f376603faffcb21540cb580c10b2ae2f720ae06ad4c9a87993e707739b3`; full panel digest `4ada5b32fc7bef693728eae89b2af0465528a09926f80cadd9b61c88b66b48d1`. Panel scoring is a separate evaluation, not part of the training receipts.

## Completed matched GPU continuation

Both unchanged 17M models completed all 2,400 additional optimizer updates (9,830,400 next-byte targets per arm). The interrupted MoLab session resumed from the exact +840 COG and +300 attention model/optimizer states; all eight score receipts survived and were verified on the same ordered 60 development articles. The original +300 receipts are byte-for-byte unchanged.

| Added updates | Native COG (bits/byte) | Cached Transformer (bits/byte) |
| --- | ---: | ---: |
| 0 | 1.754963 | 1.782704 |
| 300 | 1.748822 | 1.773917 |
| 900 | 1.724917 | 1.751546 |
| 1,600 | 1.703050 | 1.729581 |
| 2,400 | **1.685404** | **1.711843** |

Final COG loss is 1.54% lower than the matched Transformer; COG had lower loss on 55/60 articles. Paired mean difference −0.02644 bits/byte, article-bootstrap 95% interval [−0.03160, −0.02148]; this describes the article panel, not training-seed uncertainty. Both models still improved from +1,600 to +2,400, and both remained 0/60 on the strict measured 32-byte exact continuation. This establishes a real-text prediction advantage in this one matched-seed comparison, not any claim of fluent generation, binding, throughput, or enough training to reach a plateau.

Final training-checkpoint SHA-256: native COG `758d943e6d680c5e40eba424c1308a6869c216c840d20a47c6e096d8e346e839`; cached Transformer `a7a0a3245698a1d79849c20087f3028c3bcbf59d712135b7a466249936e7fd49`. Final score receipt archive SHA-256 `6bc5a89cb10473af0b633d898d9622b59a867bebec30f3d808e6376c14e5e92b`. Inference-only exports were derived from the exact verified training snapshots and do not include AdamW state.

## COG-LM-FRESH-BOUNDARY-001: did the gain reach generation?

Five frozen inference evaluations on the locked real passages, with identical evaluation IDs and three conditions. The exact word was produced by greedy decoding with no answer token fed to the model. Development dates and source splits are unchanged; no new weights were trained for this evaluation. COG and the matched Transformer are each evaluated before and after the 2,400-update continuation. Public GPT-2 is larger (124.4M parameters) and uses a different tokenizer/training history. It is a sensitivity control, not a fair comparison of architectures.

| Checkpoint | Exact word: genuine / unrelated / local | Target bits/byte with genuine | Gain vs unrelated (bits/target byte) |
| --- | ---: | ---: | ---: |
| COG before | 0 / 0 / 0 of 256 | 3.18130 | 0.00147 |
| Cached Transformer before | 0 / 0 / 0 of 256 | 3.17526 | 0.01777 |
| COG after | **0 / 0 / 0** of 256 | 3.15405 | 0.00422 |
| Cached Transformer after | **0 / 0 / 0** of 256 | 3.12656 | 0.02953 |
| Public GPT-2 positive control | **75 / 0 / 0** of 256 | n/a | n/a |

The progress in general WikiText prediction did not produce a successful free completion in this specific test. The final matched Transformer assigned the reference higher probability with genuine context than with an unrelated prefix on 150/256 passages; COG did on 131/256. This is a useful direction signal, not a diagnosis that the COG memory is broken or that the Transformer can solve the task. Both near/far inference architectures are unchanged; no end-to-end efficiency, long-distance recall, revision, or coherence claim is supported by this panel. It tests natural repeated-word endings, not handling of contradictory facts.

**Development decision:** Do not add a standalone reader, promote a writer/routing change, or repeat the same short WikiText recipe just to lower loss. Keep the native model and matched Transformer architecture fixed. Next use a common, larger real-text training mix with whole passages and more naturally occurring cases where earlier text determines the continuation, using the existing next-byte objective. Reserve a new article/book-disjoint generation panel and freeze the acceptance rule before scoring. Require a clear improvement in unaided completion over equally long unrelated context before treating changed-fact tests as an architecture verdict.

[Training and replay source](https://github.com/FPC-effortless/cdl-attention-experiment/tree/db5c91dfd78da0794f647ad72211124a93ee7bd8/research/cog-lm-slot-read-001/grounded) (native scorer, public control, independent score verifiers). Private evidence archive SHA-256 `710fa870e04070e8863ab047e95cdafb7461a8300306f346b5006c9e32a62d5d`. Both exact model-plus-AdamW checkpoints were separately recovered, verified at optimizer step 4200, and preserved in the private research archives; inference exports remain separate.
