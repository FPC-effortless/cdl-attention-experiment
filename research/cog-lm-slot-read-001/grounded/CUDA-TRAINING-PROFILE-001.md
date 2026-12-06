# COG-LM-CUDA-PROFILE-001

Both exact 17M checkpoint/AdamW parents from FOUNDATION-002 were verified against their pinned SHA-256 hashes. On a single MoLab NVIDIA RTX PRO 6000 Blackwell Server Edition, both processed the same eight real WikiText passages at 512 and 768 input bytes. PyTorch 2.11.0+cu130, FP32 tensors with high CUDA matmul precision, no autocast. For each model and context, there were four warm-up optimizer steps, nine timed steps with CUDA synchronization, and a separate traced step. The inputs were already on the GPU before timing. Temporary updates were discarded, not saved as new model checkpoints. This is a systems profile, not a training or capability evaluation.

| Context per sequence | COG median step, range | Attention median step, range | COG/attention time | Peak allocated GPU memory (COG / attention) |
|---|---:|---:|---:|---:|
| 512 bytes | 426.79 ms (399.74–523.77) | 17.86 ms (16.79–22.34) | 23.90× | 2.66 / 1.37 GiB |
| 768 bytes | 801.16 ms (759.11–811.49) | 22.67 ms (22.51–22.75) | 35.34× | 3.91 / 1.96 GiB |

At 512 bytes this is 9,597 versus 229,349 supervised byte targets per second; at 768, 7,669 versus 271,019. These are implementation-specific training results on a fixed real batch. They exclude data packing and checkpoint saves, and are not cached decoding measurements. This reproduces the direction, not the exact magnitude, of the prior training-loop wall-time difference.

## What the trace points to

At 512 bytes the trace shows **8,794 tensor-copy calls and 9,584 multiply calls** for COG, versus **46 and 224** for attention. COG also shows **8,132 slice-backward calls**, **2,452 concatenations**, **3,600 batched matrix multiplies** and **384 triangular-solve calls**. At 768 the corresponding COG counts rise to 13,114, 14,192, 12,164, 3,604, 5,424 and 576. Attention used PyTorch's CUTLASS-backed efficient causal attention path. These are operator calls in a separate trace; a call is not necessarily a kernel launch, and inclusive times, GPU kernel rows, and ATen attribution overlap. Do not sum these rows to explain the entire wall-time gap. In particular, the triangular-solve operator's self-device time alone (3.37/5.07 ms) does not explain it, and a FLOP column of zero often means the profiler has no formula for that operation.

## Engineering decision

Keep native COG's math and training objective. First isolate and reduce intermediate materialization in the scan and chunked delta update, rather than adding a new memory system. Measure an unchanged reference, scan-only optimization, and delta-only optimization on the same batches. Require matching logits, loss, gradients, state carry, and one AdamW step before interpreting speed. Profile 512 and 768 bytes again, then use the measured rates to choose a training budget that can actually test language quality. No long training run was launched; the architecture was not modified.

## Evidence

- [Exact profile runner](https://github.com/FPC-effortless/cdl-attention-experiment/blob/54e0c551258cfa72259f6d56567e6cd1a04627d5/research/cog-lm-slot-read-001/grounded/profile_training_step.py).
- [Data exposure, model lineage, and source pins](https://github.com/FPC-effortless/cdl-attention-experiment/blob/54e0c551258cfa72259f6d56567e6cd1a04627d5/research/cog-lm-slot-read-001/grounded/TRAINING-ADEQUACY-001.md).
- The compact receipt preserves every timed step and the selected operator counts directly from the completed notebook. The notebook produced all four full operator CSVs and an export with reported SHA-256 `aea5e8e45c7bbff603d84bccc967b97c77c10082f8ce1aa99422ad42a0f7e7c7`. Browser download timed out. The external archive contains the compact receipt and report, not the full export. No raw corpus, protected test examples or weights are included.
