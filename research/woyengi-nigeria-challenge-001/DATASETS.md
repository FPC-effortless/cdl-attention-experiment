# Dataset and benchmark register

Verified source pages: **6 December 2026, Africa/Lagos**. This is a source review, not a data acquisition receipt. No dataset bytes have been obtained; every immutable revision and hash is still unset. Publisher statistics have not been recounted.

The machine-readable companion, `dataset_registry.json`, records recommended roles and unresolved conditions. A **training candidate** is not a cleared input. Noncommercial restrictions can apply to commercial research and evaluation, so “evaluate only” does not itself grant permission.

## Reuse an existing evaluation framework

[AfroBench](https://github.com/McGill-NLP/AfroBench) supplies scripts and prompts for African-language evaluation, including LM Harness and API paths. Its publishers describe 64 African languages, 15 tasks and 22 datasets. It should be the main reusable broad evaluation framework. Freeze its commit, each dataset revision, language configurations, prompts, decoding and scoring. Member datasets keep separate terms; AfroBench is not a uniformly licensed training corpus.

## Text evaluation shortlist

| Dataset | Verified Nigerian coverage / splits | Proposed use and material caveat |
|---|---|---|
| [AfriMMLU](https://huggingface.co/datasets/masakhane/afrimmlu) | Hausa, Igbo, Yoruba; common per-language structure 83 validation, 25 dev, 500 test | Evaluation only. Apache-2.0 metadata. Translated knowledge questions do not establish Nigerian cultural competence. |
| [AfriXNLI](https://huggingface.co/datasets/masakhane/afrixnli) | Hausa, Igbo, Yoruba; 450 validation, 600 test per language | Evaluation only. Apache-2.0. Preserve label mapping and count invalid outputs as incorrect. |
| [AfriMGSM](https://huggingface.co/datasets/masakhane/afrimgsm) | Eight demonstrations and 250 test items per language; Hausa/Yoruba verified in split table; inspect Igbo config | Evaluation only. Apache-2.0. The README language table is incomplete relative to current metadata. |
| [FLORES+](https://huggingface.co/datasets/openlanguagedata/flores_plus) | Current card v5.0; 997 dev and 1,012 devtest per language. Hausa/Igbo/Yoruba verified; Pidgin not verified | **Never train on this benchmark or its derived translations.** CC-BY-SA-4.0 and gated evaluation-integrity conditions; pin release. |
| [AfriQA original](https://github.com/masakhane-io/afriqa) | Hausa test 300, Igbo 409, Yoruba 332; train/dev/test JSONL and some gold passages | Evaluation candidate. GitHub says CC-BY-4.0; [HF metadata/prose](https://huggingface.co/datasets/masakhane/afriqa) conflict. **Ambiguous, not cleared.** |
| [MasakhaNER 2.0 original](https://github.com/masakhane-io/masakhane-ner/blob/main/MasakhaNER2.0/README.md) | Hausa, Igbo, Yoruba, Pidgin; official splits | Exact entity-span F1 diagnostic. Original dataset says CC-BY-NC-4.0 although HF metadata says AFL. **Ambiguous, not cleared.** |
| [MAFAND-MT](https://github.com/masakhane-io/lafand-mt/blob/main/README.md) / [AfriSenti](https://huggingface.co/datasets/masakhane/afrisenti) | Nigerian-language news translation / tweet sentiment | Evaluation candidates subject to rights review; NC terms exclude them from the default commercial training pool. |

For QA, report a fixed-context reader score separately from retrieval-plus-reader performance. For translation, preserve direction and normalization; Hausa-to-English is a different task from English-to-Hausa. Do not average unrelated metrics into an unexplained “overall intelligence” score.

## Speech training candidates

### ASR: African Voices / WaZoBiaSpeech

The official [Yoruba HF card](https://huggingface.co/datasets/Africanvoice/yoruba_african_voices) reports 509.56 hours, 171,651 clips and 714 speakers, with scripted and spontaneous speech and speaker-disjoint `train/dev/dev_test`. Its example code uses an apparent wrong-language config, so inspect the actual schema before execution.

The [Pidgin HF card](https://huggingface.co/datasets/Africanvoice/naija_african_voices) reports 1,017.04 hours and 1,119 speakers. The [publisher website](https://www.africanvoices.io/download/nigerian-pidgin) instead reports 954.2 hours and 1,056 speakers. These are different reported snapshots; recompute statistics from the exact acquired revision.

Both are gated and list CC-BY-4.0 with explicit restrictions against TTS, voice cloning and biometrics. They are **ASR training candidates after access and terms review**. They must not feed the TTS lane. Speaker disjointness is currently a publisher claim, not our verified data check.

### TTS: WAXAL Nigerian subsets

The [official WAXAL card](https://huggingface.co/datasets/google/WaxalNLP) puts Hausa, Igbo, Yoruba and Nigerian Pidgin in the **Media Trust TTS component**, under CC-BY-SA-4.0. This is a suitable candidate for rights-reviewed TTS development, with separate speaker permissions and release-obligation checks.

The TTS component contains read speech and narrow speaker coverage. Collection-wide ASR hours cannot be attributed to these Nigerian subsets. Using read TTS audio as auxiliary ASR data does not establish robustness to spontaneous speech, accents or noisy telephone calls.

### NaijaS2ST

[McGill-NLP/NaijaS2ST](https://huggingface.co/datasets/McGill-NLP/NaijaS2ST) has English, Hausa, Igbo, Yoruba and Pidgin speech, with `train/dev` and a separately linked IWSLT test. Its [paper](https://arxiv.org/abs/2604.16287) describes roughly 50 hours per language. The card states CC-BY-4.0 unless otherwise stated. Preserve both speaker and text IDs, inspect original source terms, and prevent aligned audio or text from crossing protected evaluation boundaries. Speech translation and transcription must be scored separately.

## Evaluation resources excluded from default commercial training

| Resource | What was verified | Restriction |
|---|---|---|
| [NaijaVoices](https://huggingface.co/datasets/naijavoices/naijavoices-dataset) | 1,800 hours; 5,000+ speakers; Hausa, Igbo, Yoruba; language batches | Gated CC-BY-NC-SA-4.0 plus registration terms. Language batches are not a verified speaker-disjoint split. |
| [AfriSpeech-200](https://huggingface.co/datasets/intronhealth/afrispeech-200) | 200h, 2,463 speakers, 120 accents, 13 countries; train/dev/test | Gated CC-BY-NC-SA-4.0. Yoruba/Hausa/Igbo configs are **English accents**, not indigenous-language ASR. |
| [AfriSwitch](https://huggingface.co/datasets/intronhealth/AfriSwitch) | Card: 54.41h / 16,602 utterances / 14 varieties; Hausa, Igbo, Yoruba and Pidgin mixed with English | **Test only; never train or select models on it.** Gated CC-BY-NC-SA-4.0. Paper abstract reports a larger release; match artifacts before comparing published scores. |
| [SautiDB v1.2](https://zenodo.org/records/7646394) | Original source: 1,137 processed samples / 1h15m24s | Restricted CC-BY-NC-4.0. Aggregator claims of permissive licensing are insufficient. |

AfriSwitch's current card says source-media links are not included. This limits auditing shared-source leakage and grouping uncertainty estimates by original recording. Obtain suitable group metadata or explicitly report that limitation. A paper's headline WER is not a verified baseline for a different corpus release.

## Acquisition and integrity gates

Before any training/evaluation job:

1. Pin source revision and capture the applicable licence, gate conditions, permissions and provenance. Leave unresolved rights **uncleared**.
2. Recount clips, texts, duration and speakers. Validate language configs and text/audio fields against the acquired files.
3. Hash the dataset manifest and split assignments; verify speaker, recording, document and translation-family overlap.
4. Keep test audio, transcripts, paraphrases and synthetic derivatives outside the training and model-selection pool.
5. Preserve diacritics and original text. Report strict and justified normalized speech scores separately with fixed rules.
6. Publish per-language, per-domain and per-noise-condition results, plus critical names/numbers errors, silence hallucinations, latency and memory.
7. Use fresh, consented, independently held-out Nigerian task/session recordings to complement public and vendor-owned benchmarks. Human reference quality and native-speaker review remain required.

## What has not been done

No dataset download, licence agreement acceptance, training, model evaluation, native-language quality review or score reproduction occurred in this source review. The registry is ready to guide those actions; it does not claim they are complete.

