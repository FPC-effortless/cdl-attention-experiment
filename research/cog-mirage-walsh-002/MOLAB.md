# Source-pinned interactive MoLab execution

The live research notebook is [COG Walsh 002](https://molab.marimo.io/notebooks/nb_Sp7mBGJvo5tVWuWsoMVwmN). `molab.py` is a reusable marimo notebook for the same staged campaign. It does not modify the live notebook or its running cache function.

## Pins and stages

- Scientific source commit: `b5bd460557a90f577e7da2d42071e74a27303d14`.
- Source manifest SHA-256: `7a1d6d3cd68106262997468f7ba7aa93f79f6731d60aaa8da5adc74b446b5a54`; sixteen Python files are verified before import and before/after each stage panel.
- WikiText revision: `b08601e04326c79dfdd32d625aee71d232d685c3`; train and validation only.
- Twelve model configurations, seeds 17/29/43, 36 fits.
- Fixed full-run configuration: 3,072 updates, batch 32, context 1,024, FP32, validation every 256 updates. Each completed fit receives 100,663,296 target-byte presentations.
- Visible stopping points: 64, 256, 1,024 and 3,072. Changing the stopping point does not shorten or restart the full optimizer schedule.

The notebook requires an existing CUDA-enabled PyTorch installation, NumPy, huggingface_hub, pyarrow and marimo. It does not install a replacement PyTorch wheel or fall back to CPU. Open it in MoLab or with `marimo edit research/cog-mirage-walsh-002/molab.py`. Before training, an identity-keyed cached cell executes the actual `gpu_qualification.qualify()` and prints `QUALIFICATION_JSON`; all twelve arms must pass. These random-byte forward/backward/continuation checks are engineering admission, not language training. Run the four stage buttons in order. Each panel processes seeds in 17/29/43 order and the original twelve-arm order. It remains one visible cell execution; there is no detached process, timer or keepalive.

## Persistence contract

The cached API is `cached_fit(arm, seed, target, execution_identity, previous_zip=None)`. Its return value is `(result, checkpoint_zip_bytes)`. The function body is copied from the live stage64 cell. The sorted-JSON identity uses its exact keys `source`, `manifest`, `data`, `torch`, `numpy`, `python` and `gpu`. These bind scientific source commit, source-manifest hash, complete dataset manifest, PyTorch/NumPy/Python versions and GPU name. The previous ZIP is an explicit argument; its bytes are included in marimo's cache key. The launcher uses `/tmp/cog-walsh002-runs/<identity-hash-prefix>/stage-<target>/<arm>-<seed>` for each independent stage output.

When continuing, the previous bundle is restored only if the new stage directory does not exist. If an interrupted stage still has files, the unchanged trainer validates and resumes its local checkpoint. Model, optimizer, RNG, sample plan, numerical environment and scientific source checks remain the trainer's responsibility. Cached results are checked outside the cached function: returned identities, exact ZIP inventory/CRC, checkpoint digests, fixed exposure and matched per-seed sample hashes must agree.

Marimo caches return values, not filesystem side effects; therefore a cached path would be insufficient after runtime files disappear. Its official documentation also says imported module source is not automatically part of cache identity. Explicit source pins and returned ZIP bytes address these two issues. See [marimo caching](https://docs.marimo.io/api/caching/).

MoLab's [official storage notice](https://marimo.io/blog/seamless-storage-in-molab) says ordinary code-created runtime files may not be retained and that persistent caches have provider-controlled size/TTL limits. Cache availability is a recovery aid, not permanent external archival evidence. The launcher performs no automatic uploads and contains no credential or authentication URLs.

## Receipt export and limits

Each completed panel prints a small JSON receipt and offers that JSON through `mo.download`. It lists every fit, result/checkpoint hashes, cached ZIP hash/size, exact execution identity and whether the panel is a matched progress prefix or 36 completed full-budget fits. Receipt generation rejects incomplete panels and mismatched exposure. No stage before 3,072 is counted as a completed full-budget fit.

The result ZIP remains available as `stage64[(arm, seed)][1]`, `stage256[...]`, `stage1024[...]` or `stage3072[...]`. The corresponding variable `receipt64` (and so on) can be rendered or copied directly if a browser download fails. **Copying a JSON receipt preserves identities, not model/checkpoint bytes.** A displayed download link is not proof of successful export. Preserve the actual ZIP separately using an authorized storage route before claiming durable checkpoint custody.

Opening this launcher in another notebook can change marimo's cache key because function source and defining cells participate in identity. It is an operational reproduction of the live function's signature and stage-directory scheme; it does not promise cross-notebook reuse of the original live cache. Do not replace the live cached function while a stage is running.

## Optional checkpoint replay and serving profiles

After the complete step-64 panel is available, the separate **Replay 36 step-64 checkpoints and profile 12 seed-17 models** button runs inference-only verification. Clicking it does not call the training function or automatically continue another stage. The adapter follows the live replay cell's sequence, with explicit validation errors instead of optimization-sensitive assertions.

It reopens the pinned train/validation dataset cache and verifies its manifest. For all 36 cached ZIPs it compares the archive hash and size with the completed stage receipt, checks exact inventory/CRC and the recorded checkpoint SHA-256, loads the checkpoint with `weights_only=True`, constructs a fresh matching model and loads weights strictly. Full validation must cover exactly `len(validation)-1` targets, match the original recorded target count and reproduce recorded BPB to absolute error **at most 1e-10**. Zero error is reported separately from passing this tolerance.

For each of the twelve seed-17 checkpoints, the unchanged `benchmark_model` measures contexts 128/512/1024 with three timed repetitions after its discarded warmup and sixteen teacher-forced cached decode steps. It retains the runtime module's raw/compact state policies, latency samples, backing storage accounting and CUDA memory observations. This is a one-seed serving profile of progress-prefix checkpoints; it does not establish three-seed final-model performance or free-generation task success.

The resulting small JSON evidence contains the actual raw GPU qualification receipt, all 36 training result records, paired analysis, all 36 checkpoint replays and all twelve serving profiles. It prints `REPLAY_SUMMARY` with evidence size/SHA-256 and `GPU_EVIDENCE_JSON` with the full copyable text. An optional HTML data-URI download link presents the same JSON bytes. The link is an export attempt, **not verified download success**; browser support and automation behavior vary. Neither rendering nor copying the JSON exports the actual checkpoint ZIPs.

No GPU replay or timing is credited merely because this cell is present. Only its observed completed output supplies those measurements. The source/manifests and existing cached training function remain unchanged by this optional extension.

## Validation scope

The launcher is additional orchestration. It does not change frozen `train.py`, `models.py`, source manifest or dataset loader. Local syntax and pure receipt/archive checks can run without a GPU; a successful import or cell definition is not an executed scientific fit. Actual GPU admission, training progress and checkpoint export must be reported from observed live receipts.
