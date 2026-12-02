# Completed COG006 research results

Three actual T4-trained controllers each failed all 80 safe-task sessions. The
trained-weight diagnosis identifies near-chance remembered-scope selection and
candidate-position collapse, despite strong visible copying. Read the final
report before interpreting the high local-head accuracies.

The source/evidence archive preserves workspace-relative paths, the frozen006
implementation, provider JSON/logs, raw diagnostic traces, reproducibility
scripts, pair-free operator experiments, and the untrained008 loss-only repair.
Extract it into an empty directory. Run `verify_results.py` against the recovered
provider folder to repeat the independent audit; its CLI documents arguments.

The inference-weight archive contains actual trained model tensors, architecture
and source identities, and provenance hashes. It deliberately omits optimizer
and RNG state and is labeled inference-only. The complete provider archive
includes both final and resumable checkpoints, optimizer/RNG state and all raw
outputs:

[Complete trained results](COG_Agent_Memory_006_Trained_Results.zip)

[Private Kaggle run](https://www.kaggle.com/code/eweewee2/cog-agent-memory-006-60601)

The Kaggle kernel ID is 149070348 and its version number is 1. The URL's notebook
page remains the source of provider status; version 1 and source payload hashes
in the launch receipt identify the executed study. No positive capability claim
is made from oracle-assisted diagnostics.

COG007 GPU measurement is prepared but blocked pending explicit approval of its
separate private Kaggle transfer/execution. CPU operator measurements are real;
they do not substitute for GPU timings. COG008 is an implemented, untrained
loss-repair proposal. Its future panel has not been generated or scored.
