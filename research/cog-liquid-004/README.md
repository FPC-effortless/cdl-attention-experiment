# COG-LIQUID-004 — conditional inference-state compaction

Parent: `cbd7a01831bd9e10ab45c44f0ad34641c22ddc36`, `research/cog-liquid-003/model.py` (byte-identical `reference.py`). Active pretraining remains at `e6db89219a1b18c2a03b49c1568bb4d7b5ba6dfc`, run 46564856445. No architecture, weights, checkpoint names, training recipe, or active workflow changed. `model.py` compacts only carried state when gradients are disabled; tensors with compact contiguous backing are reused. Inference APIs must use `torch.no_grad()` or `torch.inference_mode()`. Storage accounting excludes model weights, temporary activations, allocator overhead and process RSS.

## Evidence and scope

22 completed paired cases on CPU FP32 (136,192 prefill token positions, 517 chunks, identical random initialization and held-out TinyStories tokens); every prefill logit and each carried tensor matched exactly, as did final decode logits and carried state across the repeated 12-token decode sequences. Seven Nano training-path diagnostics (128 tokens each) show exact gradient and loss parity. Not language-quality evidence. All tested compact states had backing storage equal to logical bytes. Median per-case prefill time change -0.26%, decode latency change +0.40%; timing is calibration only, not a statistically established acceleration. No GPU, BF16, trained-checkpoint, allocator-RSS, or 128K-256K qualification. The 17M GQA 8192-token case exceeded the execution window; it was replaced with a separately completed 2048-token case. The planned 170M 2048-token cases were not reached before timeout; 512-token cases were separately completed. Do not treat those omitted cases as successes. Raw JSONL rows and `summary.json` contain full measurements. The corpus comes from GitHub Actions artifact 15446773374, also preserved in Library `COG_LIQUID_NANO_SHARED_CORPUS.zip`; `verify.py` checks the held-out stream SHA-256 against its manifest. No new training campaign initiated.

## Reproduce (CPU, PyTorch 2.10.0, NumPy)

Unpack the shared corpus and run from this directory. `DATA` is the unpacked corpus directory.

```sh
python verify.py --size 1700000 --arms liquid,free,lfm,native,unified,gqa,gru --context 2048 --data "$DATA" --out nano.jsonl
python verify.py --size 1700000 --arms liquid,free --context 32768 --data "$DATA" --out nano_long.jsonl
python verify.py --size 1700000 --arms liquid,free,lfm,native,unified,gqa,gru --context 2048 --batch 2 --data "$DATA" --out nano_batch2.jsonl
python verify.py --size 17000000 --arms liquid,free,lfm --context 8192 --data "$DATA" --out micro.jsonl
python verify.py --size 17000000 --arms gqa --context 2048 --data "$DATA" --out micro_gqa.jsonl
python verify.py --size 170000000 --arms liquid,free --context 512 --repeats 2 --data "$DATA" --out edge.jsonl
python train_parity.py --data "$DATA"
```

Promotion decision: candidate inference optimization only. Require trained-checkpoint verification and GPU tests before production adoption. No claim that COG is more intelligent than the baselines.
