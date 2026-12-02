# COG agent memory005

This is a storage-control implementation, an executable structured continuity benchmark, and an untrained interface to native COG. It is not a trained agent release. Start with [the report](COG_Agent_Memory_005_Report.md).

- `records.py`: bounded exact record semantics, fixed metadata and candidate probes.
- `simulator.py` / `benchmark.py`: Track A supplied semantic observations with a fixed controller.
- `probe_sweep.py`: fixed-byte admission trade-off across 2/4/8/12 probe bounds.
- `learned_interface.py`: operation/identity/payload/action heads; no training runner yet.
- `results/`: final development-control evidence, including raw sessions and source hashes.
- `preliminary_results_v0/` and `preliminary_results_v1/`: superseded harness diagnostics, not final model evidence.

Read [BENCHMARK.md](BENCHMARK.md), [records_README.md](records_README.md) and [LEARNED_INTERFACE_PLAN.md](LEARNED_INTERFACE_PLAN.md) before interpreting the results. A supplied task registry and a fixed controller make the 256-session success rate a storage-contract result. No learned COG, GRU or attention agent was scored here.

## Reproduction

With Python, NumPy and CPU PyTorch installed, from this directory:

```bash
python records_tests.py
python benchmark.py --out rerun_results --slots 120 --seeds 16
python probe_sweep.py
python test_learned_interface.py
```

The native bridge test additionally requires the previously preserved COG reference implementation and original continuation checkpoint. Set `COG005_REFERENCE_DIR` to the directory containing `checkpoint_adapter.py` and its reference dependencies, and `COG005_CHECKPOINT` to `original-9401.resume.pt`. Current-workspace fixture locations are defaults, not portable requirements. Expected checkpoint SHA-256 is `33b92ca5f740d9f5359af4c2676b26dbd63a42a03920c51a16f6b7ca09f7347f`. Absence of this checkpoint is an explicit test dependency, not grounds to claim a successful native bridge.

The bridge checkpoint is in the [previous trained-checkpoint archive](https://chatgpt.com/library?file_id=libfile_fde3_f-0b7061ed68888191acfef719eeec83fc_d6ad6c4f86c88191a55fed20a976a353&account_id=personal). The prior implementation/source evidence is [available here](https://chatgpt.com/library?file_id=libfile_fde3_f-9f91e508dd608191ba9e490383b20b9d_d6ad6c4f86c88191a55fed20a976a353&account_id=personal).

Recorded backend/benchmark runs used NumPy 2.3.5. Interface checks used the recorded CPU PyTorch environment. Exact runtime and outcomes are in the JSON receipts. Timing covers Python engineering workloads and is not a GPU serving benchmark.

No credential, research training tape or reserved language-evaluation panel belongs in this package. No new external training job was submitted.
