# COG-LM-GROUNDED-001 replay

Use the exact COG-LM-SLOT-READ-001 unmodified native checkpoint
(SHA-256 cb56547b116ef3e0cb5500d7b2001716f55982d5c034d278ea8b37fc78a154ed)
and Python with PyTorch. The original run used RTX PRO 6000 Blackwell
Server Edition and PyTorch 2.11.0+cu130.

```sh
python grounded_train.py run-directory /private/path/native-weights.pt
python verify_grounded.py COG-LM-GROUNDED-001-receipts.zip COG-LM-GROUNDED-001.pt
```

The trainer fetches hash-pinned public SQuAD 1.1 official train/development and the
original TRI source. It checks that eligible official train and development
examples share neither exact article title nor paragraph bytes. The test subset
is fixed by question-ID hash before scoring, with whole short passages small
enough for the 576-byte prompt. The unmodified native checkpoint starts the sole
360-update continuation. Answer-only next-byte loss trains existing weights; no
new head, reader, architecture, synthetic supervision or provided answers at
inference. Greedy output is scored through the model's native decoder. The
unrelated-document control rotates 17 positions over dev rows, a fixed control
not checked for accidental semantic relevance; its passage is truncated only
when needed to meet the prompt budget.

Both the final checkpoint and receipt ZIP are private. The ZIP includes logs,
fixed decision rule, source, and per-question scores. No hidden test, independent
seed, attention control, generation beyond the task or dated revision is claimed.
