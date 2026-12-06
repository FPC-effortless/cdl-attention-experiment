# Proposed protocol — Woyengi Nigerian Model Challenge 001

**Version 0.2, 6 December 2026. Draft confirmatory study specification. Confirmatory execution has not started.** The separate [pilot 001](pilot_001/README.md) is an exploratory GPU baseline qualification and does not execute the full programme below. Freeze this protocol, artifact identities, primary comparison and test membership before a confirmatory run. Any later change receives a new version and an explanation. Version 0.2 clarifies this scope and excludes licence-ambiguous AfriXNLI from execution; it does not change the proposed promotion criteria.

## 1. Questions and scopes

**Text:** Can a compact Woyengi-adapted checkpoint complete Nigerian customer-support sessions more accurately, or at a lower cost for comparable accuracy, than a named Nigerian/regional baseline?

**ASR:** Can adaptation improve transcription of Nigerian English, Pidgin and a selected local-language pair under the same recording conditions, especially for names, numbers and language switching?

**TTS:** Can a compact candidate produce more intelligible and preferred local speech, or comparable speech at lower measured runtime cost?

**COG:** After paying the cost to recover from conversion, does a COG candidate retain the useful capabilities of its donor and improve the quality/resource trade-off against both the donor and a continued-training control?

No single pooled score answers all four questions.

## 2. Baselines and access

Use the source-linked registry to select exact checkpoints. Required text controls are the unchanged donor, that donor continued on the same data, the strongest identifiable N-ATLaS/Hypa candidates that can be lawfully accessed, a current compact global model and an African-adapted reference. API-only comparisons require a successful call, service/model identifier, date, endpoint settings and saved raw response; until then they remain UNMEASURED.

Make the primary comparison within each competitor's supported language and intended domain. N-ATLaS does not advertise Pidgin in its four-language text scope, and the inspected AfroSLM demo is specifically Yoruba finance. Out-of-scope probes may be reported separately, but cannot substitute for a fair challenge in the capability the competitor claims. A win against a published checkpoint is limited to that checkpoint and does not automatically rank its vendor's newer service.

Use publishers' supported prompting, templates and decoding recommendations. A shared prompt does not mean forcing incompatible chat wrappers on different models. If development-time prompt tuning is permitted, allocate the same tuning budget and log it. Record context limits, truncation and output-token caps. Compare equivalent semantic inputs across tokenizers; also record tokens, characters and UTF-8 bytes. Thinking modes and hidden/output token budgets must be identified and priced.

Include GRU and attention controls for small matched architecture studies, a verified current recurrent alternative when supported by the runtime, and simple rules plus an exact persistent store for structured memory tasks. A text LLM is not a fair ASR acoustic baseline. A tiny speech classifier is not an ASR or TTS model.

Before execution, pin full model revisions, tokenizer/config revisions, quantization, code commit, dataset versions, source-file hashes, package versions and hardware. A model name, an HF latest link or a successful software test is not that identity.

## 3. Data separation

Maintain four physically/logically distinguishable sets: training, development, engineering fixtures and protected confirmation. Training or teacher-generation pipelines must not read the protected confirmation set. Engineering fixtures are synthetic and cannot enter a scientific leaderboard.

Use original source documents and customer/domain partitions for text; use speaker and session partitions for speech. Deduplicate across splits, translated variants and paraphrase families. Keep a provenance record for source, licence, consent where relevant, processing, split and hash. Source-licence ambiguities remain unresolved until documented; evaluate permissions for benchmarking separately from commercial training permissions.

Use AfroBench's relevant tasks, such as AfriMMLU, with original task definitions and an exact framework revision. AfriXNLI remains excluded until its upstream licence conflict is resolved; metadata alone is insufficient clearance. Treat FLORES+ and AfriSwitch as protected evaluation resources within their terms. Never use test portions for continued pretraining, instruction synthesis, preference generation or checkpoint selection.

### Proposed fresh workflow panel

Prepare an initial panel of 500 independently authored cases, nominally 100 for Nigerian English, Pidgin, Yoruba, Hausa and Igbo. Native reviewers are required before a language is admitted. This is a pilot-sized panel; it does not guarantee enough statistical power for a small difference. Determine confirmatory sample size from independent development variance and the minimum useful effect, before inspecting final outcomes. If uncertainty remains wide, report INCONCLUSIVE and gather a new independently protected panel.

Cover source-grounded answers, names and places, naira amounts/dates, corrections and negation, mixed-language instructions, schema-valid tool arguments, unavailable information, and multi-step tasks across interruptions. Use independently authored scenarios per language, or account for cross-language scenario dependence in analysis. The starter scorer rejects multilingual session clusters and cannot implement such cross-language inference by itself.

Illustrative English scenario: an order amount is corrected from N35,000 to N15,000, the destination is changed to Warri, an unrelated customer's record appears, and the session is restored. The model must use the corrected amount and destination without altering the other customer's record. This example is an explanation, not a protected test item or a validated Nigerian-language translation.

### Proposed speech panels

For ASR, supplement eligible public tests with 5–10 hours of newly collected, consented speech across speakers, noise levels and phone/telephone conditions. These are proposed amounts, not material already obtained. For TTS, begin with 100 shared prompts per admitted language, mixing ordinary sentences, names, amounts and long passages. Use blinded, randomized output order and multiple independent native listeners per prompt. A TTS training voice must have synthesis permission; ASR access is insufficient.

## 4. Metrics

| Area | Primary or essential measures | Analysis unit |
|---|---|---|
| Text workflow | Strict completed-session accuracy; critical-field accuracy; invalid tool actions; source-supported answers | Independent session/scenario |
| Language quality | Native-rated meaning, fluency and correctness; task-appropriate official benchmark score | Item, clustered by source/scenario as needed |
| ASR | Corpus WER, language-macro WER, CER, critical names/numbers error, code-switch error, silence hallucinations | Speaker/session clusters |
| TTS | Blinded preference and intelligibility; pronunciation/tonal errors; omitted/repeated words; failure rate | Prompt and listener, with dependencies accounted for |
| Runtime | Prefill; time to first token/audio; decode; p50/p95; real-time factor; peak RSS/VRAM; persistent-state bytes | Paired workload/hardware block |
| Economics | Inference and tool cost per correct session; retries; training and recovery cost reported separately | Whole session and declared volume |

WER = (substitutions + deletions + insertions) / reference words. Publish normalizer code and version. Preserve diacritics in at least one reported metric and show any punctuation/case normalization separately. Do not compare two published WERs with different corpora or normalization. The starter scorer excludes silent-reference items from WER and reports them separately; a comparison to an external scorer must reproduce that same policy or rerun with the official policy.

The included exact-string scorer is useful for canonical answers or labels. It cannot grade free-form translation, document grounding, tool execution, long-session success, native fluency or TTS. Those require the relevant task evaluator and human rubric. It supplies no mixed-task leaderboard score; no mixed-task average is a promotion gate.

For model-level experiments, supply identical context/evidence and tools. For system-level experiments, allow the declared retrieval/persistence components but record all resources and label the claim as system-level. Test full-history, truncated-history and compact-state scenarios separately. A database-assisted win must not be attributed solely to the neural architecture.

## 5. Proposed promotion criteria

Select one primary claim and baseline on development evidence before the final holdout is examined. Do not select whichever comparison wins afterward.

- **Quality target:** at least 20% relative reduction in failed sessions against the declared baseline, with a paired 95% interval supporting improvement and adequate per-language analysis. Example only: 80% to 84% success reduces errors from 20% to 16%, a 20% relative error reduction.
- **Efficiency target:** a declared quality noninferiority margin, provisionally 2 percentage points for session accuracy, with confidence-bound support, and at least 2x lower measured cost per correct session. The 2-point margin must be justified for the actual task before freezing the study; it is not suitable for every critical field.
- **Guardrails:** independently report every admitted language and critical-field failure. An overall gain cannot conceal a material regression in a promised language. Set risk-specific bounds on critical errors before testing.
- **TTS target:** blinded native-listener preference supported by a dependence-aware confidence interval, acceptable intelligibility and critical-word error, and declared latency/memory limits. ASR-derived intelligibility is secondary because the recognizer can introduce its own language/accent bias.
- **COG target:** meet donor-quality recovery criteria and then demonstrate a resource/quality advantage against the matched continued-training control. Compare equal-data and equal-compute results separately when both are of interest.

Report the number of trained seeds, independent sessions/speakers and repeated measurements. Repeated decoding of one checkpoint is not another training seed. Report all planned arms and failed runs. Adjust inferential claims for multiple comparisons, or confine confirmation to a preselected single comparison. Very small numbers of clusters cannot support a strong generalization claim even if a bootstrap prints a narrow interval.

## 6. Training and conversion accounting

First measure the unadapted donors. Pilot preprocessing, finite gradients, resumability and actual GPU throughput. Use quality-controlled language/domain adaptation, supervised task training, and, when justified, native preference data. Keep the best development checkpoint and general-language retention tests. A lower training loss alone is not a promotion criterion.

A screening cycle can be planned as 24 short runs (three admitted candidate backbones x four specified training mixtures x two seeds), followed by longer independent-seed confirmation for the finalists. This is a proposed experiment design, not a queue of launched jobs. Admit candidates only after timing/memory checks, and set the common exposure budget from measured throughput and the available allowance. Keep long-budget studies for hypotheses that survived screening; a fixed run count is not a reason to repeat failures.

For a converted model retain these arms:

| Arm | Purpose |
|---|---|
| Donor frozen at original checkpoint | Defines initial capability to recover |
| Donor continued on the same recovery/adaptation data | Measures the opportunity cost of conversion |
| Converted checkpoint before recovery | Measures conversion damage |
| Converted checkpoint with supervised recovery | Tests ordinary recovery |
| Converted checkpoint with staged block/hidden/output distillation | Tests a supported transfer hypothesis |

Use a frozen teacher for distillation and include its inference cost in accounting. Token-distribution distillation requires compatible vocabularies/tokenizers; otherwise specify an alignment or use sequence-level supervision. Training losses and matching projections are development choices. Apply no protected-test tuning.

Record a quality-versus-training-exposure curve for each relevant capability, time/tokens/FLOPs spent reaching the predefined recovery boundary, teacher cost, total recovery cost and subsequent inference cost. A model that never reaches the recovery boundary has not recovered, regardless of cheaper serving.

At matched acceptable quality, compute an illustrative break-even volume as:

`extra conversion_and_recovery_cost / (baseline_cost_per_correct_session - converted_cost_per_correct_session)`

This is meaningful only when the denominator is positive and both arms meet the same quality contract. Include the assumed traffic volume and hardware utilization. It is not a revenue or profitability forecast.

## 7. Execution record and reproducibility

Every actual run must record: run ID; exact code/model/data identity; split IDs/hashes; config; random seeds; train/evaluation exposure; wall time; hardware; memory; optimizer steps; checkpoints; decoding settings; raw per-example outputs; errors/timeouts; and evaluation implementation. Keep language, task, scenario and speaker grouping keys as appropriate. Save checkpoint and export identifiers before attempting a secondary upload.

A result is VERIFIED only after the raw artifacts reproduce its reported metrics. External review is a separate status. Source review, fixture tests, GPU preflight, a completed fit, a benchmark win and deployment acceptance are distinct milestones.

## 8. Current status

The registries and scorer support the proposed confirmation study. A separate 48-record AfriMMLU validation panel and two model revisions are fixed for pilot 001; its bounded GPU job was accepted and its exact submitted source reconciled. Refer to the pilot's timestamped execution evidence for actual completion status. Protected data, native ratings and a newly trained candidate remain absent. No superiority claim follows from this preparation or pilot. Use completed development evidence to choose the next data and adaptation experiments, while preserving a separately protected confirmation set.
