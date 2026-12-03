# COG009: full-controller CPU decode measurement

The exact one-event delta adapter preserved the trained COG controller's state and decisions on the tested synthetic tensors. In this single CPU run, its median decode latency was **6.58% lower at batch 1** and **7.65% lower at batch 16**. The unchanged-prefill control showed substantial host timing noise, so these measurements are preliminary evidence of a small whole-controller effect, not a reliable production speedup. They do not establish a CUDA controller speedup or improved agent behavior.

## Protocol

- Actual completed006 COG checkpoint, SHA-256 `28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273`; 132,028 parameters, weights unchanged.
- INTEL(R) XEON(R) PLATINUM 8573C; Torch 2.15.0+cpu; FP32; one intra-op and one inter-op CPU thread.
- Identical synthetic inputs and cloned identical initial states for both implementations. Each decode trial starts from the reference controller's 512-event prefill state and carries state across 128 one-event steps.
- Three warmups and five recorded repetitions for each of eight cells. Original/adapter order was randomized within each paired trial; group order was also randomized, using fixed recorded seed 90903.
- The measured region includes the whole controller forward and Python decode loop. It excludes input generation, initial-state copying, garbage collection, hash calculation, environment execution, feature construction, external records and serving infrastructure. Garbage collection was disabled within both timed regions.
- Total execution: 16.50 seconds. No optimizer updates, GPU execution or task-panel observations.

Input hashes, exact initial/final state hashes, source hashes, raw nanosecond timings, trial order and storage measurements are retained in `CPU_CONTROLLER_RESULTS.json`.

## Measured latency

Decode timing is for 128 carried one-event steps. Prefill timing is for 512 events. Batch 16 timings process 16 streams together.

| Operation | Batch | Original median, ms | Adapter median, ms | Original / adapter |
|---|---:|---:|---:|---:|
| Decode 128 | 1 | 171.629 | 160.335 | 1.070× |
| Decode 128 | 16 | 200.127 | 184.813 | 1.083× |
| Prefill 512, unchanged control | 1 | 12.265 | 10.316 | 1.189× |
| Prefill 512, unchanged control | 16 | 93.907 | 93.657 | 1.003× |

All five recorded paired decode repetitions favored the adapter at each batch size. However, the unchanged-prefill batch 1 control showed an apparent 15.9% median improvement despite executing the same mathematical and tensor operations; batch 16 was effectively neutral, with one large adapter outlier. This demonstrates noise in the shared host. No causal prefill improvement should be claimed, and the decode effect needs an isolated replication before being treated as robust.

The earlier 007 result was a 2.6× improvement for an isolated delta operator on a Tesla T4. This 009 measurement covers the whole controller on a CPU. Those hardware and scope differences prevent deriving one speedup from the other.

## Numerical and storage checks

Before timing, both implementations had identical weights. Prefill logits and carried state were bitwise identical. Across 128 decode steps at batches 1 and 16, all 10,880 categorical choices across the five heads agreed. Maximum absolute logit discrepancy was 1.335e-5 and maximum state discrepancy was 1.669e-6; both passed the declared atol=rtol=2e-4 checks. These are numerical parity checks on synthetic feature tensors, not task-success measurements.

| Returned state, per stream | Original logical bytes | Adapter logical bytes | Original unique backing bytes | Adapter unique backing bytes |
|---|---:|---:|---:|---:|
| After 512-event prefill | 8,704 | 8,704 | 40,960 | 40,960 |
| After carried decode | 8,704 | 8,704 | 8,704 | 8,704 |

Both implementations retain 40 KiB of backing storage per stream after prefill despite 8.5 KiB of logical state, because the existing controller returns views retaining intermediate chunks. After one-event decode, both directly retained states occupy 8.5 KiB per stream. This adapter does not repair that pre-existing prefill-storage overhead. No CPU peak-memory measurement was attempted.

Independent reaggregation of the recorded JSON verified eight cells, 40 timed samples, 24 warmups, all medians and pair ratios, source hashes, and bitwise equality of every recorded unchanged-prefill output/state. The adapter's dispatch counters confirm that only one-event calls took the new path; 512-event prefills remained on the original operator.

Reproduce: `/tmp/cog003_status_venv/bin/python cog_pair_free_009/controller_benchmark/benchmark_cpu.py`. Verify and rebuild this report: `python cog_pair_free_009/controller_benchmark/verify_and_report.py`. The benchmark uses deterministic tensor fixtures and does not access a held-out task panel.
