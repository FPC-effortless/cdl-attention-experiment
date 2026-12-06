# COG-CROSSLAYER-001 — engineering candidate, 2026-12-06

Source: COG-MOLT-001 S1 PR #159, https://github.com/FPC-effortless/cdl-attention-experiment/pull/159. `native_hh.py` is an HH-only manual transcription of the inspected PR source, not a bit-identical checkout. No claim about the latest COG release. `fabric.py` uses native layer side input; two source layers each publish two 16-dimensional slots. Cross mode subscribes to one own and one other-layer slot, local mode to both own slots; both have identical parameter allocation and read width. Publication uses gated bounded averages and a learned retention gate every 32 bytes. No history-wide attention. Fixed block lag is not WhiteMatter's cyclic prefill algorithm, nor full CU-level all-to-all. State includes committed and partial accumulators plus a phase counter. No semantic labels provided.

## Reproduce engineering checks

`python check.py '/path/to/What if all Transformer layers can reach each other.txt'`

Uses first 1024 real transcript bytes, three random initializations, CPU FP32, untrained weights. Checks causality (prefix equality), arbitrary chunk split + serialized restore, disabled adapter vs native path, fixed tensor state, deep-channel intervention vs matched local control, gradient from shallow read into deeper writer. `engineering_results.json` is measured. Not scientific task or trained accuracy evidence. State bytes count carried tensor elements, not Python metadata, allocator or peak memory. Perturbation is a mechanism check only. Numerical parity is tolerance-based, not bit exact.

## GPU experiment (not executed)

Prepare disjoint train/dev document JSONL manifests from real corpora, e.g. WikiText-103. Each row must have `id` and `text`; retain upstream dataset revisions, original split identities and hash manifests. The runner rejects exact document overlap; it does not certify near-duplicate or benchmark contamination. A dataset is not supplied. No protected test data should be used for tuning. The local vs cross comparison is token- and parameter-matched, not necessarily hardware-compute-matched; the original native reference has fewer parameters. Default is 100,663,296 target bytes per fit (sampled document-contained windows, not unique corpus bytes). Run all nine combinations, preferably independently on GPUs:

```
for seed in 17 29 43; do
  for mode in native local cross; do
    python train_gpu.py --train train.jsonl --dev dev.jsonl --mode "$mode" --seed "$seed" --out "runs/$mode-$seed"
  done
done
```

GPU required; no CPU fallback. Checkpoint snapshots recorded; resume orchestration not implemented. This harness was syntax-checked only; CUDA execution unverified. Full-development BPB is stateful and document-contained. Training uses fixed independent sampled windows; long-context adaptation is not established. Before claiming a win, add independent held-out natural correction and distant-evidence evaluations, same-context Transformer comparison, decode/prefill latency and retained-state profiling on actual GPU, compute-matched training, block-size 1/8/32/128 sensitivity and inference cross-channel ablation. Require gains across seeds and no material latency regression; do not promote on engineering checks alone.
