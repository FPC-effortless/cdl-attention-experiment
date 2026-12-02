# Native COG sparse implementation 002

This continues implementation 001 within native COG. It adds a serving-state storage fix, function-preserving singleton sparse dispatch alternatives, isolated routing alternatives, and a fixed five-arm development evaluation. No transformer, Mamba or BDH sequence block is inserted. No parameters were trained and the original checkpoint is unchanged.

Read `COG_Native_Sparse_002_Report.md` for the decisions and measured limitations. The state-storage fix is supported by exact continuation checks. Sparse conversions remain unsuitable as drop-in replacements for the trained dense model; actual development loss worsens substantially.

## Reproduction

Tested runtime: Python 3.12, PyTorch 2.5.1+cpu, NumPy. Keep implementation 001 beside this directory, named either `cog040_native_sparse_impl` (download bundle) or `cog-native-sparse-001` (GitHub). The evidence ZIP includes that dependency.

```bash
cd cog040_native_sparse_002
python test_dispatch.py
python test_routing.py
python state_compaction_checks.py --checkpoint /path/to/cog-8242.resume.pt
python evaluate_development.py --checkpoint /path/to/cog-8242.resume.pt
python benchmark_and_check.py --checkpoint /path/to/cog-8242.resume.pt
```

Run timing after the other checks have finished. The checkpoint SHA-256 is enforced by the adapter. The exact development array is bundled and hash-verified. Data identity and its previously used development status are documented in `DATA_STATUS.md`; do not fit parameters to this panel. The original 924,588,878-byte training tape was not found locally and no substitute was used.

The unchanged seed-8242 checkpoint remains in the existing [replication archive](https://chatgpt.com/library?file_id=libfile_fde3_f-44ae7868cd708191b05e8311d3dd496f_d6ad6c4f86c88191a55fed20a976a353&account_id=personal); it is not copied into this package or published as a Git blob.

## Serving-state fix

```python
import torch
from variants import load_reference
from serving import advance
model, receipt = load_reference('/path/to/cog-8242.resume.pt')
model.eval()
with torch.inference_mode():
    logits, state = advance(model, prompt_ids)  # compact=True by default
    logits, state = advance(model, next_token_ids, state)
```

`advance` projects only the last token into the vocabulary and compacts oversized terminal-state backing views. Replace the old state reference with the returned state. Retaining old views or an upstream autograd graph can keep their storage alive. This is a serving-state ownership fix, not a training activation checkpointing method or a change in logical memory capacity.

## Sparse switches

- `dispatch.py`: `reference`, `singleton_bmm` and `singleton_linear`, preserving the original selected-softmax sparse function. Optimized paths apply only to one flattened token row and gather selected weights temporarily. Batched decode and prefill retain the reference dispatcher. Dispatch configuration must accompany a saved state dict.
- `routing.py`: selected-softmax and full-softmax coefficients plus an opt-in soft-probability balancing auxiliary. Full normalization changes the function; it does not supply counterfactual credit for uncomputed groups. Soft balancing does not guarantee balanced hard selections.
- `variants.py`: isolates routing changes from dispatch for the five-arm evaluation. Its integrated wrapper retains K>=2 from implementation 001; K=1 full-softmax is tested only at the standalone routing-function level.
- `evaluation_plan.json`: fixed before scoring. All five original/sparse zero-update arms are retained, including unfavorable results. No auxiliary loss or warmup was used in evaluation.

## Evidence

`development_results.json` contains all per-window losses, prediction agreement, routing counts and FFN output-norm diagnostics. Its elapsed times include diagnostic hooks and are not serving benchmarks. `benchmark_results.json` contains randomized-order raw CPU timings, full-model decode parity and temporary-weight accounting. Dispatch, routing and state-compaction tests have separate result files. Source hashes are listed in `SHA256SUMS`.

There was no training, optimizer-state migration, CUDA execution, compiled sparse kernel, process-peak-memory measurement, fresh confirmation set, deployment or merge. Sparse quality after proper training remains unknown.
