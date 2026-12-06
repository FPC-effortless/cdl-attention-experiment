# COG-LM-RECIPE-002: two fresh training draws at 40 seconds

Compared the two closest batch settings per family, effective batch 8 and 16, for the exact 17M native COG (grouped scan + affine delta) and the matched Transformer. Continued from the same pinned model and AdamW parents for both seeds, using the selected learning rates 2e-5 and 8e-5 respectively. This was variation of the training draw, not independent random model initialization. The draw reproduced the original calibration fingerprint before ruling out its exact windows and any repeated starts across the new seeds. Different windows may overlap in content. All runs used 768-byte native prediction on the pinned WikiText train partition and the same RTX PRO 6000 with FP32 tensors and high matmul precision.

All **8/8** trials completed. The sum was **6,253 disposable optimizer steps and 320.38 timed training seconds**, excluding evaluation/staging. The first attempted run exited before any steps because the validation fingerprint used different JSON separators. It was retried with the original serialization and the unchanged partition. No persistent model checkpoint or final TEST was produced/opened.

## Results

Lower bits per byte (BPB) is better. The 40-article tuning panel and separate 20-article guard were reused from calibration; neither is a new final test. Numbers below are means of two draws, batch size 8.

| Comparison | COG | Transformer |
|---|---:|---:|
| Starting tuning BPB | 1.702185 | 1.716736 |
| At equal 1,572,864 additional byte targets | **1.693564** | 1.715248 |
| Improvement at equal bytes vs own baseline | **0.008621** | 0.001488 |
| Approx. 16 s tuning BPB | **1.696701** | 1.703420 |
| Approx. 32 s tuning BPB | 1.693688 | **1.684842** |
| Approx. 40 s tuning BPB | 1.691355 | **1.672597** |
| Approx. 40 s guard BPB | 1.664041 | **1.623194** |
| Mean further byte targets at 40 s | 1,953,792 | 10,736,640 |

COG improved more from its own starting point at the largest shared byte milestone, on both draws under these selected recipes. Attention processed about **5.50×** as many bytes by 40 seconds, recovered its starting disadvantage between the measured 16- and 32-second points, and ended lower on both guard panels from the two draws (same 20 articles, separately trained weights). This separates data exposure from training time; it does not demonstrate intrinsic architecture-level sample efficiency, because the parents and selected learning rates differ. It does not measure coherent generation, factual memory, or inference efficiency.

Batch 8 beat batch 16 on both draws in each family at the equal-time endpoint. The mean margin for COG was only **0.00035 BPB**, versus **0.00346 BPB** for attention. Use batch 8 as the working continuation recipe for both models, retain batch 16 as a sensitivity check for COG, and stop iterating on this short grid. The next useful step is a longer predeclared learning curve on the working recipes with matched exposure and time checkpoints, new held-out natural generation/revision data, and checkpoint preservation. Before committing a substantive budget, account for unique vs repeated data, measure compute by family and validate a common warmup/stable/decay protocol under Training Standard 011. Do not treat the short run as proof of convergence.

## Recovery

- [Exact executed runner](https://github.com/FPC-effortless/cdl-attention-experiment/blob/1ff027244ab5ace2f0fe7739ff3acacc0e32824b/research/cog-lm-slot-read-001/grounded/recipe002/confirm_recipe.py), source SHA-256 f00c672744ff662557a66d0aa284a0ad6168534ba2091001ed4cc97702c927ea.
- With the pinned TRI and chunk modules on PYTHONPATH: `python confirm_recipe.py --wiki <pinned train.jsonl> --dev <pinned dev.jsonl> --parents <exact Foundation-002 optimizer states> --out RESULT.json`.
- The companion compact receipt preserves all 8 endpoints, clock and data milestones, draw fingerprints, update counts, and measured training time from the notebook. The full per-step and per-article receipt remains in MoLab.
