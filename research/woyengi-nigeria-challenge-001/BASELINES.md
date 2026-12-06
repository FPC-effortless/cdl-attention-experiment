# Woyengi Nigerian-model challenge — baseline register

**As of 6 December 2026. This is a source-verified candidate list, not a benchmark result.** No model weights were downloaded, no inference was run, no training job was started, and every `scores` field is `null`.

`model_registry.json` contains 21 entries. Its repository entries were checked using official Hugging Face model cards and `hub_repo_details`; service entries were checked against publisher pages. Successful reading of metadata does not establish model access or independent performance.

## Candidate groups

| Group | Exact repository or service identifier | Intended comparison |
|---|---|---|
| Nigerian text | [NCAIR1/N-ATLaS](https://huggingface.co/NCAIR1/N-ATLaS) | Multilingual 8B reference; gated, custom terms |
| Nigerian text | [hypaai/Hypa-Llama3.1-8b-SFT](https://huggingface.co/hypaai/Hypa-Llama3.1-8b-SFT) | Multilingual 8B instruction reference |
| Nigerian text | [hypaai/Hypa-Gemma4-E2B-v1](https://huggingface.co/hypaai/Hypa-Gemma4-E2B-v1) | Merged final checkpoint; publisher reports overfitting |
| Nigerian text | [hypaai/Hypa-Gemma4-E2B-v1-LoRAs](https://huggingface.co/hypaai/Hypa-Gemma4-E2B-v1-LoRAs) | Locate and verify author-recommended step-40,000 adapter |
| Global attention | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | Compact grouped-query-attention reference |
| Global current | [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | Compact DeltaNet/attention hybrid instruction reference |
| African instruction | [McGill-NLP/AfriqueQwen3.5-4B-Instruct-v1](https://huggingface.co/McGill-NLP/AfriqueQwen3.5-4B-Instruct-v1) | Resolved repository for requested v2 alias; naming must be reconciled |
| African instruction | [McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1](https://huggingface.co/McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1) | Wider-language instruction reference |
| African instruction | [McGill-NLP/AfriqueQwen3.5-9B-50Langs-Instruct-v1](https://huggingface.co/McGill-NLP/AfriqueQwen3.5-9B-50Langs-Instruct-v1) | Larger quality reference |
| TTS | [saheedniyi/YarnGPT](https://huggingface.co/saheedniyi/YarnGPT) | Original compact Nigerian-accented English reference |
| TTS | [saheedniyi/YarnGPT2](https://huggingface.co/saheedniyi/YarnGPT2) | Later multilingual candidate; per-language capability qualification |
| TTS | [hypaai/Hypa-Orpheus-3b-TTS-VC](https://huggingface.co/hypaai/Hypa-Orpheus-3b-TTS-VC) | Larger codec-token TTS/voice-cloning reference |
| ASR | [NCAIR1/Yoruba-ASR](https://huggingface.co/NCAIR1/Yoruba-ASR) | Gated Whisper-small derivative |
| ASR | [NCAIR1/Hausa-ASR](https://huggingface.co/NCAIR1/Hausa-ASR) | Gated Whisper-small derivative |
| ASR | [NCAIR1/Igbo-ASR](https://huggingface.co/NCAIR1/Igbo-ASR) | Gated Whisper-small derivative |
| ASR | [NCAIR1/NigerianAccentedEnglish](https://huggingface.co/NCAIR1/NigerianAccentedEnglish) | Gated Whisper-small derivative |
| Speech service | [Intron Sahara v2.5](https://www.intron.io/) | Versioned API/product comparison; access not tested |
| Speech service | [Spitch](https://spitch.app/) | API/product comparison; access not tested |
| Speech service | [Indigenius 2](https://indigenius.ai/models) | API/product comparison; access not tested |
| Text service | [EqualyzAI AfroSLM](https://afroslm.equalyz.ai/) | Yoruba finance demo/product comparison |
| Workflow service | [Sentient AlagoLM](https://sentientinnovationlab.com/products/alagolm/) | N-ATLaS/ICM pilot workflow; no scored model baseline yet |

## Qualifications that change a fair experiment

- **Immutable pins remain unresolved.** The inspected metadata tool did not return full commit SHAs. Every `repository_revision` is deliberately `null`. Resolve the actual revision and hash weights, configuration, tokenizer, adapters and codec dependencies before scoring. A mutable `main` is insufficient.
- **Hypa's best Gemma checkpoint is not yet identified.** Its card recommends step 40,000 over the merged final model. The adapter repository exists, but the correspondence between its root file and that step was not verified. Comparing only with the weaker final checkpoint would support a narrower claim.
- **AfriqueQwen has a naming discrepancy.** The v2 URL and metadata lookup resolve to `...-4B-Instruct-v1`, whose README heading describes v2. The registry retains the requested alias and resolved identity. Do not count them as two independent checkpoints.
- **Parameter counts are source-specific.** Hypa E2B includes roughly 5.1B weights with per-layer embeddings. Qwen3-1.7B's model card reports 1.7B while the Hub summary returned 2,031.7M. Count unique loaded parameters and measure actual device memory before making matched-budget claims. Include speech codecs and vision components where deployed.
- **Architecture categories matter.** Qwen3-1.7B is the attention reference here. Qwen3.5-2B combines Gated DeltaNet with attention and cannot serve as the pure-attention control.
- **Language coverage needs task-level verification.** YarnGPT2's summary and voice list name multiple Nigerian languages, while later card text retains English-only limitations. Indigenius's page also varies in language coverage and says Igbo is forthcoming. Do not infer proven capability from a model-family label.
- **Availability is not unrestricted licensing.** N-ATLaS and the four NCAIR ASR repositories are gated. N-ATLaS text terms include a 1,000 active-user cap without separate licensing. Hypa-Llama's body specifies inherited Llama terms even though its metadata says Apache-2.0. Retain exact terms for the chosen revision.
- **Service comparisons are separate.** No accessible weights were established for Sahara, Spitch or Indigenius. No API requests were made. Record endpoint/version, time, preprocessing, settings, returned errors and billing for any subsequent service experiment.

## Promotion from registry to executable benchmark

1. Resolve and verify checkpoint identities and licenses; preserve local source/configuration receipts.
2. Implement version-specific prompting and codecs, then run a small development-only inference qualification.
3. Freeze task definitions, language slices, generation budgets, scoring, and held-out test identities before model adaptation.
4. Collect raw outputs and hardware measurements on identical inputs; keep model quality separate from system/tool advantages.
5. Add independently reproduced scores only with linked run receipts and uncertainty estimates. Keep publisher-reported comparisons separate.

No entry in this register establishes that Woyengi has beaten the corresponding model or product.

