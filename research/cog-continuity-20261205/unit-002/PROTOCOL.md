# COG-UNIT-002: Content-based peer selection

This experiment is separate from COG-CORE, NanoCOG, and the binding repair.
COG-UNIT-001 learned imperfect sparse transport on supplied left/right cues. Its
dense two-neighbor control solved every strict family; sparse solved 1,076/2,304,
and its physical path reached the target leaf on 4,661/11,520 views. UNIT-002
asks whether a receiver can infer *which peer* to contact from its local cue and
two peer advertisements. It sees no branch index, target-leaf identity, equality
flag or route supervision. Raw tags are structured synthetic observations, not
semantic representations learned from language.

## Dependencies checked
- [Joint public results index](https://github.com/FPC-effortless/cdl-attention-experiment/blob/85ff5e86b179dc1d0e228c0ee5e74d7eee0b63dd/research/nanocog-001/RESULTS_INDEX.md): PULSE-006 already tested direct access to event content for write routing; BIND-SYN-001 already tested write-target supervision with typed equality/rank. This trial does neither. The target path is evaluated only after forward passes.
- [Native HH/Unified](https://github.com/FPC-effortless/cdl-attention-experiment/pull/119) and [MOLT](https://github.com/FPC-effortless/cdl-attention-experiment/pull/159) are architecture antecedents, not baselines or modifications in this run.

## Design and planned comparison
15 independently updated states on a fixed binary tree; three bottom-up rounds.
Weights are shared by depth to avoid assigning a different model to each absolute
peer position; thus the model tests exchangeable units, not autonomous learning
or specialization. The router uses projections of static local headers only;
the payload cannot influence scores. Each receiver scores both candidates,
chooses one before the payload transform in the hard inference path, or mixes
the messages in the dense path. Dense uses a softmax over two *local* candidates,
not full self-attention or a competitive Transformer baseline. Independent runs:
dense and straight-through top-1, three seeds, 480 steps each, 32 five-view families
per step. Both payload transforms run during straight-through training.

An exact string-of-bits lookup with XOR answers this generator by construction.
The same-input deterministic rule was verified on 20,480 views in preflight.
The GPU diagnostic also substitutes exact local matching in the *trained*
network while preserving its payload transforms and readout. Compare against
hardening an unchanged dense checkpoint to distinguish training from hard
deployment. Blank-cue, wrong-sender, no-message and two-round controls isolate
dependence on routing. No labels, IDs, paths, or checkpoints external to this
synthetic notebook are required.

## Preregistered held-out checks
Train tags all have even parity; evaluation tags all have odd parity, so the
actual tag values are disjoint. The second evaluation panel uses only distance-2
candidate pairs, the nearest distinct possible within the same parity class.
768 five-view families per panel. Views include the base, a relevant payload
flip, an irrelevant payload flip, a root-cue switch, and complete root-subtree
exchange. An entire family is right only if all five answers are right. Also
report physical route accuracy, per-level routing counts, and same-model hard
substitution. The narrow sparse promotion threshold is at least 90% strict
answer accuracy and at least 95% actual leaf selection in every seed on both
panels. Keep dense as the conservative control. Shared held-out panels are
repeated across seeds, not independent families per seed. Positive results
would not show raw-language binding, a learned graph, or silicon advantage.

## Hardware co-design
The reference holds 960 bytes of FP32 neural state and 960 more bytes of FP32
cue/tag tensors per example; neither number includes weights, scratch, allocator
overhead or input buffers. Both modes score 14 candidates; sparse inference
does seven versus fourteen nonlinear payload transforms, with the same seven
updates. The number of scored headers, not just the number of payloads, matters.
Measure synchronized batched wall time at batch 1/64/256, and compare the hard
path with the same learned dense checkpoint. No measured traffic reduction is
asserted by operation counts. Only prototype a separate header/payload tile
interface if quality passes and measured latency warrants it. The PyTorch
prototype does not establish SRAM, energy, platform-wide speed or chip area.

## Reproduce
`python qualify.py` runs the no-fit audit on CPU. The self-contained
`cog_unit_002_molab.py` contains the same code and requires CUDA to start the six
fits. Preflight is saved in PREFLIGHT.json. No model was trained in this bundle.
