# COG-GEO-TRANSPORT-001 (2026-12-07)

Independent, untrained attention-free COG research candidate. Native HH and existing geometric fusion branches are unchanged.

## Mechanism

Learned normalized prototype addressing, independently projected payload, scalar write gate, occupancy, and separate complex rotary age moments. Read before write, with a fixed zero-logit null option. Causal local mixing and a tied language-model output. Dense conventional FFN retained; GeoBus, Walsh and sparse routing intentionally deferred to isolated ablations.

For each slot:
- P' = (1-w)P + wV
- C' = (1-w)C + w
- Z' = (1-w) exp(i theta) Z + w

Affine composition is associative, allowing a work-efficient tree scan within chunks. Fixed frequency and a single ideal write yield phase proportional to elapsed age. Mixtures are lossy and periodic; there is no exact timestamp or guaranteed identity invariant. Soft writes touch all slots and can interfere. Read-before-write is not an oracle for identifying queries. No full-history token-to-token attention, no supplied keys or roles. The reference chunk scheduler is sequential between chunks and has eager dispatch and materialized intermediates; no speed claim.

## Actual local evidence

PyTorch 2.10.0+cpu, CUDA unavailable. Run `python test_model.py`:
```
PASS: 14 real/complex scan cases
PASS: causality, chunk/stream, state size, restore, gradients
PASS: rotation norm/phase, ideal hard-write isolation
Default parameters: 360002
Default per-session state bytes: 12544
```
No optimizer updates, no real-corpus quality measurements, no GPU performance test. Tests are engineering checks, not scientific training evidence. Git blobs independently matched the executed local files: model 2d33cf162b972d6581c2237cbfcf58b922acff72; tests 6536a35a367e784c9840f3342f60b077d68c5dc2. Full private research archive SHA256 4a0f7947ffdbf184e453a7746b1e2bfe0f40508a5636306d7be0001ce0a12215.

## Proposed qualification (not executed)

1. Profile and optimize fused scans and routing; verify serial/parallel, cached, gradients and mixed precision. Measure actual CUDA prefill and decode throughput, state and peak memory over context and batch scales. CPU checks only for engineering.
2. Compare native HH, GeoLM no rotation/fixed/learned rotation, phase-read disabled, and optimized matched RoPE GQA Transformer; include Gated DeltaNet and a rotational recurrent comparator where possible. Equal tuning effort, common tokenizer and pinned real corpus, paired seeds, parameter/exposure matching and separate wall-time/FLOP reports. No synthetic task scores as language-quality evidence.
3. Initial planned scales 16M and 64M with approximately 320M and 1.28B shared subword targets respectively, subject to measured compute and convergence; not a claim of universal compute optimality. Evaluate WikiText and fresh long documents, SQuAD and real long-context tasks after matched posttraining, and source-grounded factual correction/preservation. Test held out until decisions are frozen.
4. Only then add source-isolated geometric bus and Walsh/band/dense controls. Target >=95% matched Transformer task quality, <=25% persistent memory at selected context, >=5x cached decode, and >=99% verified execution where applicable. These are targets, not findings. No promotion or default-branch merge.

Related COG PRs #166, #169; related phase-rotation research https://arxiv.org/abs/2607.11897. Novelty is not established.
