# COG-Walsh synthesis: source evidence and experimental scope

Independent source review · 6 December 2026. This report proposes and bounds a combined experimental model. This reviewer performed source retrieval and exact-byte lineage checks, not scientific training or checkpoint replay.

## Implemented composition to test

The agreed candidate combines four mechanisms: the unchanged historical HH recurrent and associative memory, Walsh-banded gated FFNs, physically pruned slow state, and a source-separated cross-layer bus. Its geometric routing variant must be compared directly with the same cross-layer bus without geometry.

This is a selective synthesis of reusable modules and lessons from the broader research programme. It is not a claim that every prior architecture has been mechanically merged or that prior successes transfer automatically to the combined model.

### Twelve arms, three paired seeds, 36 prospective fits

| Arm | Mixer | Extra slow state | Cross-layer bus | Purpose |
|---|---|---|---|---|
| native | Historical wide FFN | No | None | Unmodified Native COG HH |
| walsh | Walsh + banded gated FFN | No | None | Compressed structured mixer |
| band | Same banded gated FFN | No | None | Walsh-specific control |
| dense_small | Small dense gated FFN | No | None | Similar-size dense control |
| transformer | Historical A0 | No | None | Historical attention baseline |
| native_slow | Historical wide FFN | Yes | None | Slow-state effect on HH |
| walsh_slow | Walsh-banded | Yes | None | Slow-state effect with compression |
| band_slow | Banded only | Yes | None | Walsh effect with slow state |
| native_cross | Historical wide FFN | No | Cross | Bus effect on HH |
| native_geo | Historical wide FFN | No | Geometric cross | Geometry effect on HH |
| combined_cross | Walsh-banded | Yes | Cross | Combined model without geometry |
| combined_geo | Walsh-banded | Yes | Geometric cross | Complete experimental candidate |

The original five-arm comparison remains interpretable on its own. Primary causal contrasts are Walsh versus Band; Walsh versus Dense-Small; native_slow versus native; walsh_slow versus walsh; walsh_slow versus band_slow; native_cross versus native; native_geo versus native_cross; combined_cross versus walsh_slow; and combined_geo versus combined_cross. The cross/geo pairs must use identical initial weights and parameter/state budgets.

This is a targeted ablation matrix, not the full factorial over all choices. For example, combined_geo versus native_geo changes both mixer and slow state and cannot separately attribute their interaction. Report that contrast as a combined change. Parameter compression, equal training exposure and equal compute are separate comparisons; do not imply all arms are size- or FLOP-matched.

## Verified native-source lineage

The historical model is the same Git blob at all inspected lineage points:

- REPAIR-009: commit `99a97c1b2ff9c669f4e45356b02083d3bc29a621`, `research/math-repair-009/model.py`.
- HH/U module search: commit `832230478f5a2a59ca171ea5985b645e676f353f`, `research/hh-u-search-001/model.py`.
- PR159: commit `d576e7e35d6d5e912b7df3881c86730f886194fd`, `research/cog-molt-001/S1/model.py`.
- PR167: commit `b9d7b907680e57532db0bbe906015d4c9f150cf2`, `research/cog-geo-fusion/cog_geo_fusion_002/model.py`.

Exact model bytes: **8,680**. Git blob SHA-1: `31c3555521469425d884c700aed01b48c4fab50e`. SHA-256 independently recomputed from base64-decoded original GitHub content: `eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8`.

The recovered local native source was verified byte-for-byte against this original. Its SHA-256 and byte length are included in SOURCE_MANIFEST.json. The source file is unchanged by this experiment.

[REPAIR-009 model](https://github.com/FPC-effortless/cdl-attention-experiment/blob/99a97c1b2ff9c669f4e45356b02083d3bc29a621/research/math-repair-009/model.py) · [PR159 native model](https://github.com/FPC-effortless/cdl-attention-experiment/blob/d576e7e35d6d5e912b7df3881c86730f886194fd/research/cog-molt-001/S1/model.py) · [PR167 native model](https://github.com/FPC-effortless/cdl-attention-experiment/blob/b9d7b907680e57532db0bbe906015d4c9f150cf2/research/cog-geo-fusion/cog_geo_fusion_002/model.py).

### Existing slow-only implementation

Reuse the mathematics of `PartialSide(source, 'S')` in [HH/U variants](https://github.com/FPC-effortless/cdl-attention-experiment/blob/832230478f5a2a59ca171ea5985b645e676f353f/research/hh-u-search-001/variants.py), Git blob `76ece3b4c83a30e282141db7a29beecb10a5d41e`.

It physically copies the source normalization, 128-to-16 input projection, retention buffer and first eight columns of the output projection. It carries an eight-dimensional slow state per layer. Reflection action/axes/initial-state parameters are absent. The recurrence is `slow = scan(tanh(z), sigmoid(a + retention), prior_slow)` followed by the copied output projection. Zero-initialized output projection is inherited; internal slow-feature gradients may initially be zero until that projection updates. Verify expected gradient connectivity after multiple updates rather than declaring all gradients must be nonzero on the first step.

Current `FusedHH` requires `kind == 'HH'`, never calls `native.sides`, and retains only `(layer_states, last_tokens)`. A new composition wrapper must explicitly compute and serialize slow-side state while retaining the bus's causal block phase and metadata. Merely passing a U instance to the old wrapper is not a valid integration.

## Why these modules, and what the broader evidence says

### Slow state is a candidate; reflection is not mandatory

[PR117 frozen-weight diagnostic](https://github.com/FPC-effortless/cdl-attention-experiment/pull/117#issuecomment-7235468505) reports three trained U/HH seed pairs on 276 exposed development documents. Full U (BB) achieved 1.771230746 BPB; physically pruned slow-only SS achieved 1.771232669; the same U with all side channels removed (NN) achieved 1.828713474; independently trained HH achieved 1.778909167.

SS minus BB was +0.000001923 BPB, with a paired-document-bootstrap interval [-0.000001814, +0.000005738] conditional on those fixed training seeds. Reflection marginal effects were around 1e-6 with intervals including zero. Slow-layer effects within that frozen model were approximately -0.03059 and -0.02689 BPB.

The same diagnostic measured 551.75 B/s for HH, 413.37 for U and 521.58 for physically pruned SS on its particular one-thread CPU prefill/decode workload. State was 3104/3232/3168 bytes. These are frozen-development ablations, not proof that retrained SS beats HH or that adding slow state to a compressed model will help. They justify testing slow-only before paying for mandatory reflection.

### Relational retrieval requires faithful payloads, not just correct support scores

[COG-021 completed GPU study](https://github.com/FPC-effortless/cdl-attention-experiment/pull/161) reports 36 fits, 72 verified checkpoints and independent inference replay. At full auxiliary supervision, COG achieved 29.82% sixteen-record joint complete-family accuracy versus attention's 99.61%. Its 640-byte prefix state was smaller than attention's 1280 bytes, while the measured complete warm T4 request was 15.07528 ms versus 3.29408 ms.

[Frozen 021 diagnostics in PR162](https://github.com/FPC-effortless/cdl-attention-experiment/tree/03c0bd06b9f866d5967905f51b98fcec5dbd9da1/research/cog-query-binding-022) found 384/384 correct support pairs but 271/384 correct ordered value pairs and 184/384 complete five-view families at sixteen records. Simple inference-time removal of query writes and stable-source-address substitution worsened strict accuracy. They are not confirmed drop-in repairs.

Useful sources there are `factorial021.py` (query-role/readout factorial), `cog021_controls.py` (query-write and address controls), `diagnose_readout021.py`, `commutative.py` and `ablation.py`. The [exact payload-transfer follow-up](https://github.com/FPC-effortless/cdl-attention-experiment/pull/162#issuecomment-7447495068) separates actual transport coefficients from support scores. Reuse these diagnostics in a semantic qualification campaign. The new cross-layer bus does not itself repair native delta-memory interference.

The December 5 fixed-known-identity routing success described in conversation memory was not independently recovered in this source review. A fixed identity list is unsuitable as hidden input to the raw-language arm. Keep an exact store or hard overwrite as a disclosed diagnostic, separately scored from learned language routing.

### PULSE warns against assuming that direct access repairs answers

The [COG results index](https://github.com/FPC-effortless/cdl-attention-experiment/blob/research/nanocog-001/research/nanocog-001/RESULTS_INDEX.md) records PULSE-006: current-event access improved address/write diagnostics but strict paired answers were 8/2400 versus 6/2400, with a paired interval including zero; both had 0/600 long-history pairs. In the [frozen reader study](https://github.com/FPC-effortless/cdl-attention-experiment/blob/research/nanocog-001/research/nanocog-001/PULSE_006_FROZEN_READ_RESULTS.md), even supplied correct slots did not recover complete pairs in the convention-correct-chain subset (0/21 EVENT and 0/5 CONTEXT).

The transferable lesson is to separate perception, writing, payload retention, reading and answer decoding. The synthesis does not inherit PULSE competence merely by adding a communication bus.

### CSM, LRC and COG-LR provide tests and limited components

The [CSM handoff](https://github.com/FPC-effortless/cdl-attention-experiment/blob/2a3dd21fcbd55e87eca3c4e5bb05846136b86d4f/research/csm-bdh002-handoff/README.md) records Study040 deployable methods passing three of five authored synthetic layouts and failing contrastive subjects and subordinate denials; an occurrence oracle passed all five. Its later scope and procedure studies concern typed or bounded tasks, not established raw-language skill acquisition.

[LRC-002](https://github.com/FPC-effortless/cdl-attention-experiment/pull/50) found 100% IID answers with oracle endpoint access but only 6.25% learned routing versus 5.21% local-LM performance. It diagnoses routing rather than demonstrating learned multi-hop reasoning.

The [COG-LR001–008 handoff](https://github.com/FPC-effortless/cdl-attention-experiment/blob/2d2964ca77c4fdbcce6bdef5c608cb9bc148c4d5/research/cog-lr-thread/README.md) distinguishes supplied structured composition, explicit-operation execution and autonomous discovery. LR008 withheld-combination results failed across the tested models; its restricted linear recovery was also solved by untrained delta and ridge controls, while nonlinear two-pixel recovery was 0/3072.

These lines motivate counterfactual binding, revision, role/scope, composition and increasing-depth benchmarks. They do not justify installing an engineered operator catalogue or a repeated latent loop as a proven improvement to this language model. A latent-loop arm requires matched compute and its own evidence; reflection and latent looping are intentionally excluded from the first combined candidate.

### LFM-inspired and efficiency research require complete cost accounting

[COG-EFFICIENCY-001](https://github.com/FPC-effortless/cdl-attention-experiment/pull/160), head `8ae1285541fbdfe58027883855599e3e59878ab9`, evaluated 21 trained Nano checkpoints. At 1024 prompt tokens it reported COG prefill 68.025 ms versus GRU 160.231 ms, cached decode 4.109 versus 1.481 ms/token and retained backing allocations 306.75 versus 4.5 KiB after one decode.

Reuse `storage_stats` and `compact_clone` ideas: record logical bytes and deduplicated backing allocation bytes separately, verify state persistence/continuation, and charge compaction cost if introduced. Original inherited `ru_maxrss` measurements were rejected; the corrected process-RAM record uses post-exec `/proc` readings. Whole-process RAM, carried tensors and energy are different metrics. Energy is not inferred from runtime or parameter count.

The full pretrained LFM conversion is a separate workstream with different source weights, architecture, training and licensing. It is not imported into this compact HH mixer study. The efficiency lessons and controls transfer; a trained LFM conversion result does not.

### Geometry remains a hypothesis

The recovered `cog_geo_fusion_002/README.md` reports no-fit engineering evidence and a preliminary CPU slowdown for the earlier bus; at one measured 512-byte setting, native prefill was 22.00 ms versus geo 69.92 ms. Increasing commit cadence improved throughput while increasing feedback delay. The geometry metadata is detached, hard-assignment envelopes differ from soft payload routing, and channel averaging can dilute rare events. Thus compare cross versus geo at identical cadence and do not select cadence on speed alone.

## Required interpretation and measurement limits

- A fixed Walsh transform is invertible; it does not create information. Its benefit, if any, is the inductive bias and optimization of a constrained banded nonlinear map. Walsh versus Band is indispensable.
- Replacing FFNs reduces weights, not native carried-state dimensions. Adding slow state and a bus increases carried state. A 75% state reduction cannot be inferred from the mixer parameter reduction.
- Fewer weights do not guarantee lower runtime: eager Walsh/unfold operators can be slower than dense kernels. Measure full prefill, chunked prefill, cached decode, training throughput, complete task cost and actual allocation on each stated device.
- Three seeds support a preliminary screen. A nonsignificant difference is not evidence of equivalence or preserved intelligence. Freeze noninferiority thresholds, report per-seed results and uncertainty, and establish competence of the reference on each task.
- Byte-language loss alone cannot establish agentic ability, causal reasoning or long-horizon memory. If all models fail a semantic task, a relative comparison cannot demonstrate retained competence.
- Preserve failed runs and checkpoints; do not silently widen numerical tolerances or tune on protected test outcomes.
- Source recovery, passing engineering invariants, completed training, independent inference replay and external replication are distinct achievements.

The [unified research programme](https://github.com/FPC-effortless/veritas/blob/main/integrations/research_lab/examples/frontier_unified_program.json) calls for A/B/A+B controls, shared state contracts, matched discovery seeds, failure accounting and independent replay. It is a coordination specification, not evidence that every historical lane has passed.

