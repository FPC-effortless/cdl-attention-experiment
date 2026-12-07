# PG-19 validation: native next-word use of earlier prose

The benchmark uses only the 50 official [PG-19 validation books](https://github.com/google-deepmind/pg19). The inventory records official object generations, MD5 values and SHA-256 digests. The builder selects at most one natural continuation per book with the target repeated earlier but not present in the final 96 bytes. The genuine arm sees 768 bytes; the unrelated arm replaces the first 672 bytes with a matching-length slice from another book and keeps the exact same final 96 bytes; local-only receives the final 96 bytes alone. No gold span, target, address or separate reader is supplied during generation. This probes one narrow use of earlier context, not factual correction, binding in general, or broad language competence.

The builder selected all 50; the 13-word overlap screen against the exact pinned WikiText training corpus flagged one genuine prompt in two training articles, so its whole paired case is removed from every reported arm. Other checks covered the exact WikiText dev partition, saved DWIE and LAMBADA panels, and title matches to WikiText headings. No exact matching titles were detected. These screens are not proof of absence of paraphrased or untracked pretraining overlap. GPT-2 is only a panel sensitivity reference; its own training contamination was not ruled out.

Only the earlier exact Foundation-002 COG and Transformer checkpoints are used here. Both are continuation step 2,400 (optimizer step 4,200); they are not the new, final CURVE-003 checkpoints. The native long-context generation qualification remains open. The official PG-19 test split was not accessed. Give the next validation pass a stronger positive control before admitting a final test. Do not use teacher-forced loss in place of exact generated words.

## Executed results: 49 audited validation cases per arm

| Frozen model | Genuine context | Unrelated prefix | Local only |
|:--|--:|--:|--:|
| Foundation-002 COG | 0/49 | 0/49 | 0/49 |
| Foundation-002 Transformer | 0/49 | 0/49 | 0/49 |
| GPT-2 reference | 6/49 | 1/49 | 2/49 |

COG's teacher-forced target bits per byte were 2.795/2.814/2.771; the Transformer's were 2.821/2.887/2.834. COG having somewhat lower loss on these targets did not convert to a single exact completion. Its local-only loss was slightly better than its genuine-context loss; do not infer a native memory advantage. GPT-2 registered five genuine-only wins against the unrelated prefix and four against local-only, with no reverse wins (one-sided paired exact p=.03125 and .0625, respectively, descriptive on development). The positive control has a modest context signal but does not establish a robust final benchmark. With both 17M models at floor, this panel cannot distinguish a COG-specific binding defect from general undertraining.

No new training was run. No final CURVE-003 COG checkpoint was found in the scoped searches of connected Drive, Library and local checkpoint-sized files; the final MoLab cache check is documented in the parent curve report. Do not infer that all unseen copies are lost. Before a reproduction, verify a representative checkpoint-sized export from the actual GPU runtime to owner-only storage; do not start another full training run first.

## Replay

- Use the pinned [native model source](https://github.com/FPC-effortless/cdl-attention-experiment/blob/4220b57e751ea1d50d2a9e2bec2eedf76fd980b7/research/cog-lm-context-002-paired/tri_parent.py), SHA-256 954590745aae2ed3f0305af002850b24b2f384256aa9c0d1ec09b4b2f686ce24.
- To fetch texts, request the Google Cloud Storage JSON inventory for bucket deepmind-gutenberg, with literal prefix validation/ and item fields name,size,generation,md5Hash, and save as validation-index.json. Run fetch.py from that directory, then build_validation.py. The private archive already preserves the verified generation-qualified inventory and built prompts. Official title metadata is https://raw.githubusercontent.com/google-deepmind/pg19/master/metadata.csv.
- Use positive_control.py with the pinned openai-community/gpt2 revision 607a30d783dfa663caf39e06633721c8d4cfcd7e. Python 3.12, PyTorch 2.10.0 CPU, transformers 4.51.3. The local safetensors SHA-256 is in SUMMARY.json.
- Run native_eval.py with the source directory, original checkpoint, SHA-256, arm, and the approved development panel digest from SUMMARY.json. 768 byte prompts match the training window; no additional task training.
- Run audit.py with the two pinned WikiText JSONL partitions and the earlier panels. Run summarize.py after model evaluation to exclude flagged books under a common rule and report paired outcomes. Exact first-word results require an emitted word delimiter; teacher-forced native target BPB is reported separately.
