# COG Agent Memory 006

Read `COG_Agent_Memory_006_Report.md` for the scope and `PROTOCOL.md` plus
`STUDY_MANIFEST.json` for the frozen experiment. This is a structured-event
controller study, not a language-model release. Scientific fits require CUDA.

The evidence archive preserves a workspace-relative source layout:

```text
cog_agent_memory_006/
cog_agent_memory_005/records.py
recovered/evidence/cog040_native_sparse_impl/
```

Extract that archive into one directory. Alternatively, point
`COG006_REFERENCE_DIR` at the audited native source directory containing
`checkpoint_adapter.py`, `grouped_ffn.py`, and `reference/`, and place the
unchanged 005 record module beside the 006 study directory as shown above.
Dependencies are Python, NumPy and PyTorch. The actual runtime versions are
recorded in every fit and engineering receipt.

Engineering checks from the extracted workspace root:

```bash
python -m unittest discover -s cog_agent_memory_006 -p test_environment.py -v
python cog_agent_memory_006/launch_preflight.py --device cpu --output local_check.json
python cog_agent_memory_006/check_restart.py
```

The checkpoint test makes three tiny engineering optimizer updates. It does
not run a scientific fit. Existing check receipts and superseded evidence are
preserved; do not present these as learned performance.

Reproduce one complete GPU arm:

```bash
python cog_agent_memory_006/train.py --arm cog --output fits/cog --seed 60601 --decisions 2097152 --batch-size 16 --tbptt 128 --device cuda:0 --max-seconds 9000
```

Use `gru` and `mlp` with their own output directories and the same settings.
Resume a stopped arm with `--resume fits/cog/latest.pt` and the same identity.
Source, configuration and runtime checks reject incompatible resumes.

Only after all three fits have completed:

```bash
python cog_agent_memory_006/evaluate.py --checkpoints fits/cog/complete.pt fits/gru/complete.pt fits/mlp/complete.pt --output evaluation --device cuda:0 --panel final --batch-size 16 --sessions-per-delay 16 --delays 0 64 256 1024 4096
```

The evaluator verifies identical corpus digests and exposure before opening
the final panel. It saves each completed delay/intervention cell, including
raw session counters. A timed-out partial panel must remain labeled partial.

`launch/submit_once.py` is deliberately not an automatic retry mechanism.
It records an attempted submission before contacting Kaggle and the returned
kernel identity before polling or uploads. An uncertain attempt requires a
remote-state check. No credentials are included in the evidence or source.
