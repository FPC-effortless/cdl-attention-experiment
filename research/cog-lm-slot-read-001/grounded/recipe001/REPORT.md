# COG-LM-RECIPE-001: same-time and same-text training calibration

The optimized 17M native COG and matched 17M causal Transformer each received six short tuning trials on MoLab's RTX PRO 6000, using their exact Foundation-002 model and AdamW states. Grid: constant learning rates 2e-5, 4e-5, and 8e-5; effective batch sizes eight and sixteen, using accumulation for sixteen. Each used an identical 768-byte authentic WikiText draw prefix, FP32 tensors with CUDA matmul precision high, and a 16-second synchronized training-loop budget, stopping after the update that crossed it. The endpoint trial ranking used a 40-article development subset. A disjoint 20-article subset from the existing development split was opened only for the two selected recipes. It is a calibration guard, not independent upstream data or final TEST.

All twelve trials completed. The training-loop budget totaled **192.63 seconds** and **3,737 disposable optimizer updates**. Stage overhead and scoring are not included. No final model weights were promoted or kept by this experiment.

| Selected by equal-time tuning loss | Native COG, optimized | Transformer |
|---|---:|---:|
| Learning rate | 2e-5 | 8e-5 |
| Effective batch | 16 | 16 |
| Training time | 16.138 s | 16.019 s |
| Byte targets | 811,008 | 4,411,392 |
| Tuning BPB, before → after | 1.702185 → 1.695063 | 1.716736 → 1.694702 |
| Guard BPB, before → after | 1.682552 → 1.673149 | 1.699398 → 1.666914 |

Lower bits per byte (BPB) is better. The attention recipe saw **5.44×** as many bytes at the same time cap and ended **0.00623 BPB lower** on the guard even though its starting guard loss was higher. At exactly **589,824 further byte targets** (96 micro-batches), the same two selected configurations showed **1.696061** COG and **1.713150** attention on tuning; changes from their starting points were **−0.006124** and **−0.003586**. COG's absolute advantage at equal bytes was already present before this continuation; it is not an architectural win established by this screen. The endpoints and the matched-data milestones answer different questions and should not be pooled.

The screen gives a useful training decision: carry forward COG at 2e-5 and attention at 8e-5 as provisional starting points, not final recipes. COG batch 8 at 2e-5 was only 0.000201 BPB behind batch 16; attention batch 8 at 8e-5 was only 0.000217 behind batch 16. Do not treat those margins as reliable batch-size choices from one draw. The high rate tested made COG worse on the tuning set in both batch arms. Next run the winner and nearest alternative on new fixed draws, capture longer training curves at both common byte counts and common time, and pick budgets from the curves before opening an independent language/revision test. No language quality, inference or scaling claim follows from this screen.

## Replay and evidence

- [Preregistered runner](https://github.com/FPC-effortless/cdl-attention-experiment/blob/42bffd68444c7aa451c3004c344e44f32e6babf6/research/cog-lm-slot-read-001/grounded/recipe001/calibrate_recipe.py); source digest 25706198a1f3452cb02b939c715012c6272046a78bb56b629eeafaf7bb9f4e53.
- With the frozen TRI and chunk modules on PYTHONPATH, run: `python calibrate_recipe.py --wiki <pinned TRAIN jsonl> --dev <pinned DEV jsonl> --parents <exact {cog,attention}-2400.pt originals> --out RESULT.json`.
- GPU compact receipt records all 12 endpoints, two matched-data milestones, ordered draw digests, seconds, target counts, peak allocations, and the guard means displayed by MoLab (exit 0). Full per-step and per-article results remain in the notebook. The archive excludes corpus text and checkpoint files.
