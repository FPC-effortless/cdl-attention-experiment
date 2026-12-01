# COG-PIXEL-001 — engineering package

Status: local engineering preflight passed. No actual Atlas data bytes recovered, no production training, no visual-quality results, no GPU run, no GitHub commit/upload. This is not a canonical current COG release.

## Source identity
- Repository: FPC-effortless/cdl-attention-experiment
- Commit: 99a97c1b2ff9c669f4e45356b02083d3bc29a621
- File: research/math-repair-009/model.py
- Git blob SHA-1: 31c3555521469425d884c700aed01b48c4fab50e
- SHA-256: eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8

`repair009.py` is byte-identical to the GitHub blob. `pixel_model.py` is a new wrapper. The inherited local role/address frontend is preserved; position and caption conditioning are added after that frontend, so routing itself is not directly conditioned by either in this first version. The shared caption encoder is a GRU; attention-free does not mean exclusively COG. Spatial arms gather causal neighbor embeddings and keep a full prefix of integer tokens; this is not a bounded-row optimized implementation. GQA and GRU controls share the local frontend, positional embeddings and caption encoder; they include 528 gradient-disconnected routing-head parameters. A standalone conventional PixelCNN and matched diffusion baseline are still required.

## Reproduce engineering tests
Python with PyTorch 2.10, NumPy and Pillow.

    python verify.py
    python state_probe.py

`preflight.json` contains the random-initialization causal, chunked, incremental, conditioning and backward checks for nine models and two traversals. `state_probe.json` contains three full sampled 16x16 CPU timings per model (one thread) and logical carried tensor bytes including encoded caption, excluding model weights, transient allocations, position buffers, output canvas and runtime overhead. It is not a quality-matched performance result. One separate fixture check verified the dataset traversal/shift and subject-disjoint internal development split; one random-input optimizer update for AdamW and Muon verified the optimizer plumbing. No fitting on actual training sprites occurred.

## Atlas data gate
Remote dataset card: https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m
Archive: https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m/resolve/main/pixel-art-16x16-1.4m.zip
Remote published SHA-256: 6c9771d1f0db422d7f360f3104bef1fc3cfebf87b6caba2dc7b1a6c1bcb7f24b
The published dataset is synthetic, with captions inherited from prompts and qualified CC0 dedication. Review Krea terms and third-party rights before admitting it. The runner checks the exact archive hash, dimensions and split counts; actual archive ingestion was not tested because archive bytes were not available. A nonempty rights-receipt file is required by the runner but does not independently validate its contents. The official validation split is excluded from training/development; internal development is split by subject hash, not exact image-family deduplication. Family/perceptual duplicate audit is required before scientific evaluation.

## Proposed 48-fit campaign
`campaign.json` is an undispatched proposal: eight models x two traversals x three seeds at ~1.7M trainable parameters each, one fixed budget per arm. Before dispatch: run data rights and byte admission, measure training throughput and GPU memory, validate FP32 GPU parity, calibrate LR/gradient clipping and freeze the final schedule. Equal steps, batch size, target pixel count, seed-specific row order, caption information and palette are required. Muon uses the hidden matrix parameters with AdamW for embeddings, biases and other excluded parameters; a separate optimizer study is proposed. The script supports an adjustable clip threshold; zero disables clipping. Configuration values are proposals, not optimized settings.

Example command after the gates pass (paths are examples):

    python train.py --archive /path/to/verified-atlas.zip --rights-receipt /path/to/approved-receipt.txt --out /path/to/new-run --arm HH --traversal raster --seed 1001 --steps 40000 --batch 32 --device cuda

The CLI logs exact exposure, train and dev index hashes, source/data hashes, gradient norm, parameters, timing and internal development NLL (including foreground). It does not yet implement resume, checkpoint recovery, multi-GPU distribution, a frozen free-generation evaluator, or independent scientific review. The complete train CLI has not run on Atlas. GPU FP32 numerical support for the original triangular solve has not been verified. Do not infer GPU performance or commercial eligibility from the CPU preflight.

    python sample.py /path/to/completed-run 'a red sword' sword.png --seed 1001

This exporter requires a trained checkpoint. No untrained samples are presented as pixel-art outputs.
