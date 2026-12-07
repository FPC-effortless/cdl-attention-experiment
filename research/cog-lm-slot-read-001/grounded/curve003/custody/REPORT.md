# COG-CUSTODY-001 — verified fallback restart

The previous CURVE-003 loop treats a cached JSON receipt as sufficient to
skip a milestone even when the corresponding resumable checkpoint is absent.
It also removes its working checkpoint after copying it into the notebook
cache, without independent archival read-back. These are verified workflow
weaknesses, not proof of why particular checkpoint blobs disappeared.

Both exact FOUNDATION-002 parent files were independently fetched from
private ChatGPT Library storage into a fresh directory (408,563,858 bytes in
total). Their pinned SHA-256 digests matched. Both restored their trained
weights and their AdamW state. A disposable update on 128 genuine WikiText-103
development targets advanced every active optimizer slot from 4200 to 4201:
330 slots for COG and 134 for attention. The latter leaves four unused local
key/value projection tensors dormant. No resulting weights were saved. The
verifier refused a missing attention file and a real checkpoint truncated by
one byte, before loading or updating either model.

This qualifies fallback recovery, not the architectural results, CUDA
resume equivalence, or MoLab export. The later COG weights are still missing.
No GPU job was started. Do not relabel the 4200-step fallback as the final
checkpoint or re-run the original matched campaign just to recreate an
unarchived file.

## Reproduce
Use Python 3.12, PyTorch 2.10, NumPy and the exact TRI source pinned to
`4220b57e751ea1d50d2a9e2bec2eedf76fd980b7` at
`research/cog-lm-context-002-paired/tri_parent.py`. Place that module next to
`verify_restore.py`. Run `bash replay.sh /abs/python /abs/restored-cog.pt
/abs/restored-attention.pt /abs/tri-corpus.zip` using the original TRI archive
and two independently retrieved private files. For a later comparable
milestone, call `verify_restore.py` with its pinned steps, hashes and draw ID.
Never use untrusted receipts to choose a digest. The payload is loaded with
`weights_only=True` only after its full digest matches.

## Next campaign rule
Do not admit a restart on a receipt alone. Before a full GPU launch, prove
one existing same-size checkpoint travels from the actual training runner
to owner-controlled storage and back. Keep the working blob until remote
read-back and hash verification pass. Mark a matched milestone restartable
only when both blobs pass independent read-back and lineage checks. Missing
or mismatched blobs block that milestone; stop explicitly rather than
quietly falling back and replaying work. The included verifier implements
the pair-level preflight; the historic runner was not changed.
