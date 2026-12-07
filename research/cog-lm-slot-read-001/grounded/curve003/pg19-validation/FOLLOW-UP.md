# PG-19 validation follow-up: context use before exact generation

The final CURVE-003 Transformer was loaded from its exact MoLab CUDA checkpoint after 50,331,648 additional WikiText bytes. No new training. The paired final COG weights were not available and COG was not evaluated at this later milestone. The same 49 development books and exclusions from the [PG-19 validation experiment](./README.md) were applied. PG-19 TEST was not opened.

| Model | Genuine-context exact | Unrelated prefix exact | Local-only exact |
|:--|--:|--:|--:|
| Earlier matched Transformer | 0/49 | 0/49 | 0/49 |
| Final CURVE-003 Transformer | 0/49 | 0/49 | 0/49 |
| Qwen2.5-0.5B frozen positive control | 17/49 | 2/49 | 0/49 |

The final Transformer's teacher-forced target loss was **1.7791 bits/byte** with the genuine passage, **2.8111** with an unrelated prefix, and **2.7185** with just the final 96 bytes. Every case favored the genuine passage over the unrelated prefix (49/49), and 47/49 favored it over local-only. Book-paired 95% bootstrap intervals for the improvements were [0.8443, 1.2249] and [0.7485, 1.1320] bits/byte respectively. The earlier Transformer genuine-context loss was 2.8211. The additional training coincided with much stronger use of the original context, without a single exact greedy completion. Native output, target score, and unknown general binding remain distinct; this is one continued model, not a controlled architecture ranking.

The separately trained larger Qwen is a positive control, not a matched baseline. On the unchanged development panel, it scored 15 genuine-only wins versus unrelated and 17 versus local-only, with no reverse wins. Its pretrained-data overlap with PG-19 could not be ruled out. Its tokenizer and training budget are not comparable to the 17M byte models.

## Replay and custody

- Score with the original validation scripts in this directory, pinning the panel and weight SHA-256 in the JSON receipts. Final attention uses native_eval.py with --arm attention, --device cuda, the original pinned source, and the exact final CURVE-003 file. Qwen uses positive_control.py with the linked model revision below and the same 8-token greedy cap; compare_qwen.py applies the previously frozen overlap exclusion and calculates paired results.
- Qwen source: https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987 . Config sets use_sliding_window=false; contexts are 768 bytes or less.
- The 204,209,159-byte final attention checkpoint matches its original training receipt in MoLab. The supported Files-panel download did not yield a completed transfer to this workspace. No copy was verified in private Drive or Library, and no outside restore was claimed. The per-case final attention result remains in the MoLab run folder with its hash pinned here. The missing final COG payload was not recovered. Do not run a full reproduction before verifying a private export and restore route for actual checkpoint bytes.
