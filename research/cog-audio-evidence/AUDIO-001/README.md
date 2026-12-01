# Woyengi Audio / COG-AUDIO-001

## Local stem splitter

The `splitter.py` front end wraps the existing Demucs v4 model. It is not powered by the COG pilot checkpoints. Use a Python environment with PyTorch, FFmpeg (particularly for MP3 decoding), and the dependencies below. The first run requires internet access to download Demucs weights; model download rights and commercial terms must be independently checked.

```bash
python -m pip install -r requirements.txt
python splitter.py --ui
```

Open the local address printed by Gradio (normally `http://127.0.0.1:7860`). Upload an audio file, choose four or six stems, and select CPU or CUDA. Audio is processed locally. The wrapper returns WAVs and a ZIP. Six-stem quality is experimental, notably piano. To use the CLI:

```bash
python splitter.py recording.wav --out outputs
python splitter.py recording.wav --six --device cpu --out outputs
```

Validation: the UI constructed successfully; mocked 4- and 6-stem plumbing/ZIP tests passed. The actual pretrained attempt failed because the environment could not resolve the official Demucs download host (see `pretrained_smoke.log`). No end-to-end Demucs inference has been verified here. Temporary run directories are not automatically removed by the MVP; delete them after saving outputs. Do not expose this local demo to the public internet without authentication, file limits and cleanup.

## Research pilot

Reproduce (single CPU thread):

```bash
python experiment.py --steps 60 --seeds 11 23 37
python ablation.py
```

The pilot uses freshly initialized one-block adaptations of REPAIR-009, not the current full Native/Unified language models or pretrained COG checkpoints. Source: https://github.com/FPC-effortless/cdl-attention-experiment/blob/research/cog-math-repair-009-cpu/research/math-repair-009/model.py ; original source blob SHA `31c3555521469425d884c700aed01b48c4fab50e`. Changes: D=64, direct continuous magnitude encoder, learned role/key/value projection, single block, real softmax spectral masks, uniform scan path in train/eval, no original byte tokenizer or decoder. These are adapted implementations, not a bit-for-bit parity-tested port. GQA uses causal RoPE with full KV history. GRU and stateless FrameMLP controls have the same encoder and output head. Each model is ~100k params; all receive the same seed-paired minibatch indices, AdamW at 0.001, 60 steps, batch 8. No optimizer search. Each source waveform was synthesized at 8kHz in 1.024-second mono clips, using distinct RNG seeds for 192 train and 48 held mixtures. No commercial music or real vocals. `results.json` contains per-clip SI-SDR, losses, timings and state sizes; `ablation.json` contains post-hoc reset checks. Times are frame-core-only, not end-to-end audio or device latency; centered STFT uses lookahead. The repeated-frame state-size probes measure retained tensor elements, not RSS or long-horizon accuracy. All three source masks sum to unity by construction, so reconstruction consistency is not evidence of high-quality separation. No true musical benchmark, multi-minute identity evaluation, optimized kernel, or production qualification. The experiment was defined before its results, but not externally preregistered. No claim of statistical significance.

The `example_mixture.wav` and `ground_truth_*.wav` are original synthetic examples, and `{architecture}_{source}.wav` are predictions for the same held mixture from seed 11. The .pt files are the trained research checkpoints. These cannot isolate real vocals or instruments reliably.

External references: https://github.com/facebookresearch/demucs ; https://zenodo.org/records/3338373 ; https://www.isca-archive.org/interspeech_2025/yang25d_interspeech.html .
