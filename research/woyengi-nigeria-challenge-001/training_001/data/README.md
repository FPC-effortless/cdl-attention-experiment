# Aya original-human training pack 001

**Created and checked: 6 December 2026.** This pack is ready for a bounded adapter engineering experiment. It has not been used to train a model, and its language quality has not been certified by native-speaker review.

## Actual retained data

| Language | Training pairs | Development pairs |
|---|---:|---:|
| English (`eng`) | 477 | 53 |
| Hausa (`hau`) | 477 | 53 |
| Igbo (`ibo`) | 477 | 53 |
| Yoruba (`yor`) | 477 | 53 |
| **Total** | **1,908** | **212** |

The JSONL files total **1,647,707 bytes**. Each record includes `id`, `language`, `source_group_id`, `prompt`, `target`, source row index and source provenance. Prompt and target strings match the original source exactly. There is no oversampling or text truncation. The English rows are general English, not verified Nigerian English. There are no Pidgin examples in this pack.

`manifest.json` records the exact file hashes, source revision, selection seed, licence and all 164 API-page receipts. `qualification_audit.json` records exclusions, contributors and overlap checks. `INDEPENDENT_DATA_CHECK.json` independently verifies each retained string against its cached original row and checks the final split identities.

## Source, licence and acquisition

Source: [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset), revision **`f9ea04583f02a8f86404ff6c58bf75fe637df8a2`**, config `default`, source split **`train`**. Only rows whose `annotation_type` is exactly **`original-annotations`** were acquired: 2,384 Hausa, 707 Igbo, 10,928 Yoruba and 2,164 English rows. Aya's re-annotations and the separate Aya Collection were excluded.

Each filtered API page carried the matching `x-revision` header, the expected total count and no truncated cells. The original parquet path and its published LFS hash are recorded; that full file was not downloaded. No test or demographics rows were accessed.

The originating publisher explicitly permits academic and commercial use under **Apache-2.0**. `AYA_SOURCE_README.md` preserves the pinned source card and attribution/citation; `LICENSE-APACHE-2.0.txt` preserves the licence. Credit the Aya Open Science Initiative contributors and Cohere Labs, and retain applicable notices when redistributing this derivative.

## What the split establishes

The builder removes duplicate **punctuation-insensitive exact normalized prompt** pairs and conservatively excludes prompt groups with differing normalized targets. Shared normalized answers of at least 80 characters also link surviving rows. A fixed seeded hash assigns these observed text groups to training or development before balanced sampling. The limiting qualified Igbo development pool contains 53 rows, producing the 477/53 allocation for every language.

Training and development IDs, observed text groups and normalized exact prompts are disjoint. All 48 questions in the existing public AfriMMLU development panel were checked as normalized substrings of **both prompts and targets**; no matches were found. This check does not establish general benchmark decontamination.

**The groups are not claimed to be statistically independent.** The source does not provide translation-family IDs, so cross-language semantic overlap is unresolved. Semantic paraphrases are not comprehensively detected. Annotators occur in both splits: **34 contributor groups are shared**. User identifiers are not model inputs; the pack contains a derived contributor-group identifier solely for auditing.

## Material limitations measured in this acquisition

- **Contributor concentration:** one contributor supplies 96.0% of the original Yoruba pool. In the selected Yoruba data, the largest contributor supplies 380/477 training rows (79.7%) and 43/53 development rows (81.1%). This is a narrow sample of writing styles.
- **Length selection:** the pinned Qwen3-1.7B tokenizer excluded 8,825 source rows above 480 raw prompt-plus-target tokens; 8,699 were Yoruba. Sixteen leading-newline targets were also excluded to preserve template behavior. This substantially favors shorter Yoruba responses.
- **Duplicate/answer conflicts:** after initial qualification, 751 duplicate rows and 163 rows with conflicting prompt targets were excluded. These are mechanical rules, not proof that the remaining answers are correct.
- **Public data exposure:** pretraining contamination cannot be ruled out. Development-loss improvement on these examples does not establish broad language quality, cultural competence or superiority over another model.

The 480-token prefilter reserves approximate space for the official chat template. The trainer must independently check the complete template against its **512-token limit**, preserve the original assistant target and record any remaining rejection by ID/language. The pinned tokenizer files and hashes appear in the manifest; only tokenizer computation was used, with no model weights loaded.

## Rebuild

`build_aya_pack.py` uses Python's standard library plus `tokenizers` (recorded version in the manifest). It refuses to overwrite an existing retained pack and keeps raw API pages and tokenizer dependencies outside the publication directory:

```bash
python build_aya_pack.py \
  --cache-dir /path/outside/the/package/aya-cache \
  --benchmark /path/to/pilot_001/pilot_dev.jsonl \
  --output-dir /new/path/to/data
```

Cached page bytes are checked against their receipts. Fresh API access is accepted only while its revision matches the pinned source; if the live source changes, acquisition fails instead of silently substituting new data. The pinned source-parquet location remains recorded for an independently verified alternative acquisition. Retained train/dev hashes are the authoritative identity for this experiment.
