# Architecture research evidence

Owner directive, 2026-12-05: use real research, real experiments and real tests. No synthetic data or synthetic tests for research claims.

- Use real source material or measurements, provenance and usage information, and an independent held-out benchmark. Preserve real failure cases instead of redesigning the test around a favorable outcome.
- Compare against appropriate trained competitors on identical inputs and budgets. For deployment claims evaluate the full native architecture, measure real workloads at comparable quality, and report latency/memory without leaving out preprocessing, lookup, or verification.
- Keep existing synthetic artifacts in the historical record, labeled non-qualifying. Do not use their scores to support a claim about the architecture's real capability.
- Save the source revision, data versions and checksums, official splits, all run settings, per-seed results, predictions where shareable, and clear replay instructions. Report what the measurement decides. Stop, revise, or advance based on the test, not on whether a result sounds promising.
