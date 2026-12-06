# Woyengi Nigerian Model Challenge 001

**Prepared 6 December 2026 (Africa/Lagos). Status: source review, evaluation starter, frozen GPU baseline pilot, and preparation for a first language adapter. See the pilot status below for actual execution evidence. No model training or capability win is recorded in this package.**

## Execution pilot

[Pilot 001](pilot_001/README.md) fixes 48 AfriMMLU validation examples, two immutable public model revisions, and a private Kaggle GPU execution bundle. It compares Qwen3 and Hypa-Llama3.1 using the same bounded inference contract. The panel consists of four language versions of 12 underlying questions; it is a runtime qualification and exploratory diagnostic, not a protected competitive evaluation.

The pilot's [data plan](pilot_001/PILOT_DATA_PLAN.md), [acquisition manifest](pilot_001/acquisition_manifest.json), [model pins](pilot_001/model_pins.json), and [launch runbook](pilot_001/KAGGLE_RUNBOOK.md) preserve its inputs and limits. AfriXNLI was excluded before inference because its upstream licence conflicts with its dataset metadata. Training and COG comparisons remain separate, unperformed stages.

The [latest execution checkpoint](pilot_001/EXECUTION_STATUS.md) separates the original job's last observed queued state from its now unknown current state. The recovery watch remains paused. A separate [interactive MoLab notebook](pilot_001/molab/) was created and passed CUDA device discovery on an RTX PRO 6000, but no fallback inference was started. The interrupted Kaggle browser sign-in and subsequent loss of the temporary execution connection prevented a fresh provider check or verified MoLab shutdown. Baseline outputs remain unrecovered. A terminal original without usable results and fresh hardware qualification are required before fallback inference.

## First adapter preparation

[Training experiment 001](training_001/) prepares a bounded Qwen3 LoRA qualification using original human annotations from the licensed [Aya Dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset/tree/f9ea04583f02a8f86404ff6c58bf75fe637df8a2). Its English, Hausa, Igbo and Yoruba subsets come only from the released training split. The retained pack contains **1,908 training pairs and 212 development pairs: 477 + 53 per language**. The files, source and tokenizer hashes, filtering counts, observed-text grouping, contributor concentration and leakage limitations are documented in the [data manifest](training_001/data/manifest.json). English is general English, not verified Nigerian English; this first pack contains no Pidgin training data.

The pack has important limits. A single contributor supplied 79.7% of retained Yoruba training examples and 81.1% of its development examples; contributors overlap across the two splits. The raw token cap excluded 8,699 Yoruba source rows and favors shorter examples. Observed exact prompt/group disjointness and zero detected overlap with the public 48-row pilot do not establish semantic independence or clean pretraining histories. This is a qualification pack, not sufficient evidence for a broad Nigerian-language claim.

The proposed first recipe trains only adapters over the frozen quantized parent, with assistant-response-only loss, at most one committed pass over the retained training examples, and bounded optimizer steps and wall time. Recovery may replay work; attempted and committed exposure must be reported separately. Local fixture checks qualify code paths such as masking and checkpoint restore. They do not establish GPU compatibility, completed language-model training or improved language quality. The baseline results and measured runtime remain prerequisites to an actual training admission; this preparation does not change the existing submitted pilot.

## Decision

Build a family of compact Nigerian-language models around a first measurable customer-support task: understand a request, preserve names and amounts, use supplied documents accurately, update the right record, and continue correctly after an interruption. Evaluate text, speech recognition, and speech generation separately before evaluating the complete voice agent.

The first release candidate should come from adapting an already capable compact checkpoint. Continue the attention-free COG and pretrained-to-COG conversion research against the same tasks. A production improvement and an architectural improvement are separate findings; each needs its own control.

The competitor review supports undertaking a focused contest. It does not establish that existing Woyengi models beat any named competitor.

## What was established

- **Concrete language checkpoints exist.** N-ATLaS, Hypa's Llama and Gemma derivatives, and current AfriqueLLM releases are identifiable candidates. Use their own chat templates and strongest identifiable recommended checkpoints. Hypa's Gemma card recommends an intermediate adapter whose exact artifact identity still needs verification.
- **The list mixes checkpoints and services.** Sahara's current advertised version is v2.5. Spitch and Indigenius require service-level access and version records for direct comparison. A result against a downloadable YarnGPT checkpoint does not rank the current commercial YarnGPT service.
- **Public evidence has different strength.** AfroSLM's inspected demo is scoped to Yoruba finance. AlagoLM's official page describes a pilot using demonstration data. Missing public measurements mean unranked, not weak.
- **Data rights affect the product path.** Some speech and text datasets are noncommercial or have conflicting licence statements. WaZoBiaSpeech explicitly restricts voice synthesis despite a CC-BY label. Its ASR suitability cannot be transferred to a TTS project. WAXAL offers relevant Nigerian TTS subsets with their own terms.
- **Current global/regional baselines matter.** Include a compact global checkpoint and an African-adapted checkpoint. Winning against an older local release alone would not establish general competitiveness.

See [BASELINES.md](BASELINES.md), [model_registry.json](model_registry.json), [DATASETS.md](DATASETS.md), and [dataset_registry.json](dataset_registry.json) for official source links and unresolved identities. Entries with null revisions are discovery records, not execution-ready pinned artifacts.

## Where Woyengi's evidence currently helps

The published [COG-EFFICIENCY-002 report](https://github.com/FPC-effortless/cdl-attention-experiment/blob/df5dcc87280801440fae4c2a76064a560bf42378/research/cog-efficiency-002/REPORT.md) is a relevant systems starting point. It measures a roughly 1.7M-parameter **Liquid-style hybrid** with convolution, COG memory, and sliding attention. At a 1,024-token prompt, the optimized runtime reduces CPU decode from 4.5813 to 3.4609 ms/token and retained backing allocation from 2,726.625 to 304.5 KiB. GRU remains at 1.6615 ms/token. These are checkpoint-backed CPU measurements; they do not show Nigerian-language quality, pure Native COG superiority, GPU speed, energy use, or mobile performance.

The proposed programme gives each existing line a useful role:

| Woyengi line | Role in this challenge | Evidence needed for promotion |
|---|---|---|
| Pretrained language adaptation | First capable Nigerian support model | Native-reviewed task success and comparison with unchanged donor |
| LFM-inspired small architectures | Controlled architecture and scaling studies | Equal-exposure quality and measured training/inference curves |
| Pretrained-to-COG conversion | Transfer useful capabilities into a more efficient runtime | Recovery to donor quality, matched continued-training control, full conversion cost |
| Attention-free Native/Unified COG | Original architecture research | Meaningful language and memory gains over attention, GRU and current recurrent alternatives |
| Persistence and exact stores | Interrupted workflow control | Correct updates, isolation, restore and cost per completed session |
| OCR | Input for document-grounded workflows | Document/field accuracy and end-to-end benefit |
| Speech recognition and synthesis | Voice input/output | Speaker-disjoint ASR results and blinded native-listener TTS results |
| Veritas | Evaluation and evidence custody | Pinned artifacts, raw predictions, independent rerun and reproducible receipts |

## Recommended release order

1. **Text support specialist.** Compare compact pretrained candidates, select using development data, and adapt for Nigerian English and Pidgin first while evaluating Yoruba, Hausa and Igbo readiness. Publish only language coverage supported by qualified evaluation. Include source-grounded answers, exact fields, corrections, and tool instructions.
2. **Speech recognition specialist.** Adapt a pretrained acoustic model for noisy Nigerian English/Pidgin and a selected local-language pair. The contest is names, amounts, mixed-language speech, silence and latency, not merely clean read speech.
3. **Speech generation specialist.** Compare against YarnGPT2 and Hypa-Orpheus checkpoints plus accessible services. Assess pronunciation, tonal correctness, intelligibility, omissions/repetitions, and streaming speed using the same text.
4. **Integrated persistent voice agent.** Connect the individually evaluated components. Attribute gains and failures to the component or system that caused them.

Ubenwa-style clinical detection, insurance fraud, KYC and fashion-image generation require different datasets, labels and deployment criteria. They are not ranked by this language/voice benchmark.

## Training approach

For text, start with unchanged-base measurements. [QLoRA](https://arxiv.org/abs/2305.14314) is a researched option for fitting adapters on a frozen quantized checkpoint; [PEFT's official guidance](https://huggingface.co/docs/peft/developer_guides/quantization) documents implementation considerations. A 1–3B pilot is a proposed starting scale, not a verified fit on the available hardware. Measure actual peak memory, throughput and checkpoint/resume before selecting an exposure budget.

Use language adaptation only where the donor shows a language deficit, then supervised examples of the target tasks, followed by preference tuning when native reviewers can provide reliable paired judgments. Keep general-language examples in the mixture and check for forgetting. Teacher-generated examples need source-grounded checks and native review; they are not automatically correct training labels.

For conversion, use a staged recovery recipe inspired by [MOHAWK](https://github.com/goombalab/phi-mamba) and [LoLCATs](https://github.com/HazyResearch/lolcats): align replacement blocks, distil hidden/output behaviour, then perform supervised recovery. These are precedents for cross-architecture transfer, not validated COG recipes. Use the same tokenizer for token-level distribution matching or implement an explicit alignment if tokenizers differ. Preference optimization such as [DPO](https://arxiv.org/abs/2305.18290) is a later option; it does not establish that the converted model has recovered lost knowledge or memory.

An initial 10–20M reviewed-token adaptation is a **proposed pilot**, with longer exposure conditional on development results. It is not a promised winning budget. For example, [AfriqueLLM](https://github.com/McGill-NLP/AfriqueLLM) publishes a much larger continued-pretraining programme. Transfer and narrow task specialization are what make a smaller new budget plausible.

## What counts as winning

Choose the primary claim before the protected test is opened. A proposed quality target is a 20% relative reduction in failed sessions against a named baseline, accompanied by a paired confidence interval supporting improvement and language-specific checks. A proposed efficiency target is comparable quality within a predeclared margin at half the measured cost per correct session. These are target choices, not results.

Report prefill, decode, first-audio latency, real-time factor, peak memory, persistent-state bytes, training exposure, and retries separately. Measure energy directly when making an energy claim. Do not equate tensor storage with process memory, latency with energy, or lower audio-token loss with natural-sounding speech.

## Package use and next execution requirements

Read [PROTOCOL.md](PROTOCOL.md) for study design, controls, acceptance criteria and recovery accounting. Read [SCORING.md](SCORING.md) for the limited local scorer. Use [AfroBench](https://github.com/McGill-NLP/AfroBench) for the broad language tasks; the included code only adds simple exact-answer and strict ASR comparisons over already-produced predictions.

The next execution needs immutable model/dataset revisions and hashes, access to any gated artifacts or API targets, a fixed development corpus, a separately protected holdout, native-language evaluation, and a measured runtime budget. No null registry field may be silently filled with an assumption. Existing authorization to conduct research does not make an unavailable account, dataset or GPU available.

The package contains no model weights, customer conversations, protected test material or access tokens. Its public Aya training subset carries source attribution, licence and provenance records. Engineering checks of the starter scorer are documented in VALIDATION.md; later experiment directories record their own checks. None of these checks is a model-quality evaluation.
