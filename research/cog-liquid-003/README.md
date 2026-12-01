# COG-LIQUID-003: streaming systems calibration and corpus custody

Parent implementation: e6db89219a1b18c2a03b49c1568bb4d7b5ba6dfc, research/cog-liquid-001/model.py (original model copied unchanged). Active training campaign: https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46564856445 . Shared corpus artifact 15446773374, archive SHA256 8fc0bf35768d045ca269ecdadafaa5db704a3648060f9e90e0fe4486939756dc. Corpus manifest in this archive; the 33 MiB corpus is preserved separately in Library as COG_LIQUID_NANO_SHARED_CORPUS.zip.

## Protocol and scope
- CPU FP32, two torch threads, batch 1, seed 17; actual held-out token stream from the pinned campaign; randomly initialized weights (NOT trained quality results).
- Fixed 256-token streaming prefill chunks; record cumulative prefill time and throughput; 3 repeats of 8 forced one-token decode steps from the same compact starting state, median mean latency per token. Prefill timing has one trajectory per arm; no confidence intervals, hardware/allocator and host contention not controlled. Do not interpret as GPU performance, RSS or energy.
- Logical bytes from tensor shape and dtype; raw backing bytes count unique PyTorch storage pointers. Explicitly cloning tensors produces compact state. Full-cache cloning is not a production recommendation; decode timing starts after compaction and excludes copy time. Compare next-token logits with raw versus compact state; threshold 1e-5; all 40 completed rows exactly 0.0 max error. No claim of trained long-context accuracy.
- Nano all seven arms, Micro and Edge liquid/free/lfm/gqa. Contexts Nano and Micro 256/2048/8192, Edge 256/2048. 40/41 requested cases complete; Edge free at 2048 execution timed out (not model failure). All rows preserved; no partial result promoted. Token, tokenizer and model hashes verified in run metadata.

## Reproduce
Extract the shared corpus zip into data/. Run `python serve_calibration.py --data data --out nano.jsonl --size 1700000` and analogous commands with 17000000 and 170000000. `--arms free` can rerun the incomplete Edge arm without restarting other arms. Preserve a separate filename for the retry. Use pinned PyTorch 2.10.0 CPU and NumPy 2.x. Archive does not include checkpoint weights or dataset bytes.

## Findings
At Nano 8192 tokens liquid vs GQA: 12018 vs 2896 prefill tokens/s; compact state 311808 vs 37748736 bytes. At Micro 8192 liquid vs GQA: 2985 vs 1025 prefill tokens/s; 1050720 vs 125829120 bytes. At Edge 2048 liquid vs LFM: 350 vs 422 prefill tokens/s; 50.21 vs 59.17 ms/token; compact state 3514368 vs 28446720 bytes. LFM wins prefill at Edge in this calibration. GRU smallest/fastest decode at Nano. No promotion before matched trained evidence. Actual device RAM, quantization, energy and GPU BF16 remain unqualified.
