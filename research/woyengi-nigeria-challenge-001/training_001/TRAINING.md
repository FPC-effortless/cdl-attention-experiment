# First LoRA adaptation: prepared, not trained

This is a bounded prospective qualification recipe for `Qwen/Qwen3-1.7B` at
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. No pretrained weights were loaded
and no actual-model training was performed while preparing it. No capability
gain, benchmark win, GPU compatibility or GPU throughput has been established.

## Frozen data and supervision

The source is `CohereLabs/aya_dataset` at
`f9ea04583f02a8f86404ff6c58bf75fe637df8a2`, original human annotations from its
training split only. The selected pack has 1,908 training rows (477 each of
English, Hausa, Igbo and Yoruba) and 212 development rows (53 each). It does not
oversample rows. The source-group split, selection procedure, contributor audit,
license and exclusions are in `data/manifest.json` and the data pack notes.

Manifest SHA256:
`7ba0eeb48311da8c8025b26988ae2d53948808a57a1ab8ce9c9d31889df26b73`.
The runner verifies this hash, both split hashes, row counts, source revision and
annotation filter. It rejects duplicate IDs/prompt-answer pairs, train/dev source
group or normalized prompt overlap, missing languages and more than 600 selected
rows per language across both splits. Exact grouping is not proof of independence
between annotators or translated/near-duplicate content. The selected Yoruba data
is concentrated in one contributor, and contributors can occur in both splits;
the data audit records these limitations.

Only the source prompt enters the user message. The answer enters a separate
assistant message. The official pinned chat template uses `enable_thinking=False`.
The runner verifies that rendering has not changed the answer, and that the
tokenized prompt is an exact prefix of the full example. All prompt tokens are
masked with `-100`. Supervision covers the original assistant answer and its EOS,
excluding the template newline after EOS. Control-token ambiguity, target text
changed by the template and sequences longer than 512 tokens are rejected with
row IDs and reasons. Nothing is silently truncated. Development targets are never
used for gradients; this runner does not score the development split.

`masking_qualification.json` records an offline check using the actual pinned
tokenizer JSON and official Jinja template. All 2,120 selected examples passed.
Training examples contain 262,824 input tokens and 198,412 supervised answer/EOS
tokens; their longest sequence has 490 tokens. Development examples have 29,984
input tokens, 23,475 supervised tokens and a maximum of 492. That check used local
`tokenizers==0.22.2` and `jinja2==3.1.6`; the prospective GPU recipe pins
`tokenizers==0.22.1` and repeats tokenization/auditing in its actual environment.
The check did not execute the Transformers or PEFT model loader.

## Prospective recipe and limits

| Setting | Value |
|---|---|
| Base | Pinned Qwen3-1.7B, safetensors, no remote code |
| Quantized base | NF4, nested quantization, FP16 compute |
| Adapter | LoRA rank 16, alpha 32, dropout 0.05, no bias |
| Target modules | q/k/v/o projections and gate/up/down projections |
| Trainable parameters | Adapter only; actual count recorded after loading |
| Optimizer | AdamW, learning rate 0.0002, weight decay 0.01, betas 0.9/0.999 |
| Schedule | Cosine, 3% warmup rounded up, gradient norm clip 1.0 |
| Microbatch / accumulation | 1 example / 16 examples |
| Loss reduction | Mean across all supervised tokens in the full accumulated group |
| Sequence limit | 512 total tokens, rejection rather than truncation |
| Committed schedule | At most one shuffled epoch, no repeat or oversampling |
| Optimizer ceiling | 200 updates; 1,908 accepted training rows imply 120 updates |
| Walltime ceiling | 2,700 seconds including loading, preparation and checkpoints |
| Save reserve | Begin graceful stop with 60 seconds left; supervisor enforces deadline |
| Checkpoints | At initialization, every 20 optimizer updates, and graceful termination |
| Seed | 20261206 |

These choices are initial engineering settings, not settings selected from model
results. The final partial accumulation group is normalized by its actual
supervised-token count. Loss, gradients and adapter weights must remain finite;
an overflow/error aborts instead of silently dropping an update. FP16 gradient
scaling starts at 1024. Eager attention and non-reentrant gradient checkpointing
are enabled. Deterministic algorithms are requested and TF32 is disabled, but
bit-identical GPU replay has not been qualified.

Pinned Python packages are `transformers==4.57.3`, `peft==0.17.1`,
`accelerate==1.12.0`, `bitsandbytes==0.48.2`, `safetensors==0.7.0`,
`huggingface-hub==0.36.0`, and `tokenizers==0.22.1`. PEFT's PyPI metadata and
versioned primary documentation were checked for the interfaces used here.
The actual PyTorch/CUDA version, GPU, package versions, model parameters and memory
are recorded when a GPU run is eventually started. No production inference
latency or serving cost is measured by this training runner.

## Validation and eventual execution

From this directory, the following command validates only local data and config.
It imports no model library and performs no training:

```bash
python train_lora.py \
  --manifest data/manifest.json \
  --manifest-sha256 7ba0eeb48311da8c8025b26988ae2d53948808a57a1ab8ce9c9d31889df26b73 \
  --validate-only
python -m unittest -v test_train_lora.py
```

The prepared GPU command, to use only when a suitable GPU run is authorized and
available, is:

```bash
python train_lora.py \
  --manifest data/manifest.json \
  --manifest-sha256 7ba0eeb48311da8c8025b26988ae2d53948808a57a1ab8ce9c9d31889df26b73 \
  --device cuda:0 \
  --output runs/aya_original_lora_001
```

The default is cache-only. Add `--allow-download` explicitly if the pinned model
and tokenizer must be fetched. There is no actual-model CPU training option.
The output directory must be new and outside the source-data directory. The
script installs no dependencies, submits no remote jobs, publishes nothing and
does not overwrite original data. Lower sequence, step and walltime ceilings can
be supplied; increasing them above the fixed caps is rejected.

## Outputs, recovery and work accounting

The run records its recipe and source hashes, actual runtime, token IDs and
labels, accepted/rejected rows, deterministic order, optimizer-step loss,
per-language committed-row counts, memory and elapsed time. The final result
distinguishes a completed accepted-data epoch from a budget-limited partial run.
An incomplete run must be described as incomplete, even if it saved an adapter.

Each complete checkpoint includes the adapter in safetensors format, optimizer,
scheduler, AMP scaler, Python/Torch/CUDA RNG state and the next sample cursor.
Checkpoint metadata binds the recipe, runner source, immutable base revision,
both data splits, exact tokenization, sample order and runtime environment. File
hashes are verified before loading, and optimizer state uses
`torch.load(..., weights_only=True)`. Checkpoints are written to a temporary
directory and made visible only after completion. A partial checkpoint is never
eligible for resume.

To resume, supply `--resume runs/earlier_run/checkpoints/step-000020` and a new
`--output`, with the same source manifest and recipe. Preserve the earlier run's
terminal `run_receipt.json` alongside its checkpoints. A changed recipe, source,
tokenization, environment, selected CUDA device or model pin is refused. The earlier launch's observed
walltime is deducted, so resume does not extend this experiment's budget. If the
budget is exhausted, the runner refuses another attempt under the same recipe.

The committed sample schedule contains one epoch. Actual compute can include
repeated exposure: a failed partial group is discarded, and recovery can replay
updates performed after the last saved checkpoint. `attempts.jsonl` and
`work_accounting.json` separately record started rows/tokens, completed forwards,
completed backwards and incomplete/discarded groups. The supervisor carries
observed counts across the resume receipt chain and flags previously committed
rows outside the selected checkpoint. Started token counts describe the scheduled
row, not proof that every operation completed. Forced termination can leave a
final event unrecorded, so work counts are explicitly lower bounds, not an exact
total. These diagnostic journals add synchronization and filesystem overhead.

The seven local synthetic tests cover exact answer masking/diacritics, rejection
of a merged token boundary, fail-closed caps/identity, shifted-loss masking and
tiny-model optimizer/RNG resume with mid-group budget rollback and durable work
accounting, and supervisor SIGTERM/unexpected-error cleanup of small sleeping
processes. They establish these engineering properties only. Actual PEFT adapter
save/load, quantized GPU training and the model's capability still require a
successful run and separate evaluation.

## Primary API references

- [PEFT 0.17.1 on PyPI](https://pypi.org/project/peft/0.17.1/)
- [PEFT quantization guide](https://huggingface.co/docs/peft/v0.17.0/en/developer_guides/quantization)
- [PEFT model save/load interface](https://huggingface.co/docs/peft/v0.17.0/en/package_reference/peft_model)
- [Transformers 4.57.3 Qwen3 documentation](https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/qwen3)
- [PyTorch AMP accumulation examples](https://docs.pytorch.org/docs/2.10/notes/amp_examples.html)
