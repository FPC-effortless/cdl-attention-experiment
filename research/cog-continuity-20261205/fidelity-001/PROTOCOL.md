# COG-FIDELITY-001: bounded memory qualification with paired revisions

This directly extends the **memory-fidelity** lane, not the COG independent-unit
alias series. No main-repository changes or protected test access.

## No duplicated research

The [joint index](https://github.com/FPC-effortless/cdl-attention-experiment/blob/85ff5e86b179dc1d0e228c0ee5e74d7eee0b63dd/research/nanocog-001/RESULTS_INDEX.md),
[COG-021](https://github.com/FPC-effortless/cdl-attention-experiment/pull/161)
and [COG-BIND-022](https://github.com/FPC-effortless/cdl-attention-experiment/pull/162)
were checked. The original frozen probes, query-role/readout factorial, and
CPU no-fit additive/commutative benchmarks are not rerun here. A prior repair
with a shared list of known identities showed that separate addresses could
rescue the task. This trial asks what happens **without a preset vocabulary of
identities or stored history replay**, at the same 512-byte matrix budget for
shared and partitioned delta. The source-pinned original COG checkpoint is not
run here; the local delta control implements the relevant operator on the new
interface. Neither that control nor the narrow attention comparator is a
claim about complete COG or a flagship Transformer.

## Intervention and comparisons

A typed event contains the observed five-character name and an observed
categorical value, plus its position in the input stream. The query presents
two observed spellings. There is no gold entity index, target slot, preset
identity table, latest-write label, or route supervision. Exact equality of
literal spellings is available to any arm, including deterministic controls.
This intentionally isolates memory from alias resolution or natural-language
parsing. Do not claim general relational reasoning.

Compare 12 GPU fits: three paired seeds across normalized delta on one 16 x 8
matrix, the same total matrix with four disjoint four-coordinate shards,
recency-aware narrow attention over the event history, and a 16-slot overwrite
bank with learned payload encoding/readout. Sharding uses a fixed arithmetic
hash of observed spelling to choose 1 of 4 blocks. It is not a learned router
and stores no table of test names. The exact slot bank allocates at first
observation and overwrites only on an exact stored spelling match. A full bank
rejects a novel name rather than overwriting another; this is a no-fit
capacity check, not a learned overflow-qualification claim. An exact bounded
dictionary storing the raw observed value is a nonlearned ceiling and time
baseline; a neural approach should not be assumed preferable on this task.
Learned models share encoders and readout where applicable; the exact slot
control intentionally bypasses the learned name encoder. Report active and
allocated parameters separately (3,897–3,898 active for delta/shard/attention;
344 active for exact-address neural slots). All get the same task answers, data
order, training exposure and 480 optimizer steps.

Each held-out family asks both names in each of five views: only a different
person updated; only the target updated; both updated; two target revisions;
the same two target revisions in reverse order. A strict family requires all
10 answers. Train and test names have disjoint initial-character populations.
Panels at 8 and 16 live facts stratify the queried pair by same versus different
shard. Evaluate measured strict accuracy, unchanged facts, chronological
reversal, and latency, not just correct retrieval. Additive accumulation is a
no-fit negative chronology control, not another training arm; it receives
identical writes in reverse order. Analytically, its final mathematical state
is the same regardless of order.

## No-fit checks and co-design

Exact lookup passed all 10,240 held-out view inputs in preflight. With the
untrained sharded delta operator, unrelated writes to a different shard left
the queried block bit-identical on 512 histories. That is an isolation result,
not evidence the trained models pass the same-shard panel or answer correctly.
Controlled update identity checked on 8,192 random examples; additive reverse
control differs only by floating-point roundoff. All models checked
mid-history split/restart against continuous forward and finite gradients.

Logical carried bytes: 512 shared/sharded delta; 592 for exact-address neural
slots including spelling keys; 96 for exact scalar lookup; attention carries
97 bytes per retained/padded event (16 FP32 key components, 8 FP32 values,
one bool). Attention here materializes padding frames, so its maximum at 16
live facts is 1,746 bytes across 18 event frames; padding can be avoided by
another implementation. These are logical tensors, not peak RAM. Benchmark
synchronized complete calls in the same eager PyTorch runtime, including the
address method, writes, both reads, and neural output when present, at batch
1/32/128, with already device-resident observations. No claimed silicon win.
A cross-shard gain without same-shard qualification is not a deployment pass.
Predeclared promotion for sharded delta: at 16 live facts, each seed must
reach at least 90% strict and at least 95% of the matched attention score
on both strata, then beat the shared-delta latency or tie it within 5%
at batch 1 and 32. Keep all negative results. Even if it qualifies here,
require nonliteral identities and authentic text before a broader claim.

Run `python fidelity.py` for preflight. `cog_fidelity_001_molab.py` is the
self-contained CUDA-only runner. All data and weights start synthetic/fresh;
nothing is loaded from private files, tested checkpoints, or protected panels.
No GPU training was performed when preparing this bundle.
