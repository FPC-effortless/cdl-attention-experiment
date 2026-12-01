# COG-AUDIO-002 — sample-rendered stereo source separation

Research-only: not qualified for real music, vocals, commercial use or production. The dataset download failed (DNS), so the original arrangements are procedurally generated from the installed TimGM6mb soundfont at 16 kHz. The soundfont is GPL-2; see included attribution. The library itself and 337 MiB generated dataset are not included. Reconstruct the dataset with the exact soundfont and libfluidsynth. No commercial clearance of audio or model weights is asserted. Different General MIDI programs are withheld, not independently recorded instruments; underlying samples may be shared. The source clips are about 2.048 seconds, and the 4-class instrument labels omit vocals. A 60-update pilot is not a converged training comparison.

## Reproduction

Python, NumPy, SciPy, PyTorch and SoundFile; rendering also needs libfluidsynth and `/usr/share/sounds/sf2/TimGM6mb.sf2` (Debian package timgm6mb-soundfont). Install dependencies, then run sequentially to limit RAM:

```
python render.py
python train.py --seed 11 --steps 60
python train.py --seed 23 --steps 60
python train.py --seed 37 --steps 60
python spectral_control.py
python check_stream.py
python aggregate.py
python verify_all.py
```

Three initial parallel workers exceeded 4 GiB container memory; two died before any results. The ref STFT was then computed in blocks of 8 clips to reduce peak memory. Seeds 23 and 37 restarted from scratch; all 27 results and checkpoints completed. The change did not alter the protocol (same dataset, architecture, loss, seed and batch schedule), though floating-point implementation may differ. The spectral-template comparison and oracle masks were added after seeing preliminary results, and are exploratory, not preregistered. No official recorded-music benchmark was accessed. Parameter matching by FF width gives 349,937–350,062 total trainable parameters. Complex heads use more parameters for the output head and correspondingly fewer in the FF block; phase-mask comparison is therefore fixed-total-parameter rather than fixed-backbone capacity. COG operators are the one-block 64-wide adaptations from AUDIO-001, whose original REPAIR-009 source blob is 31c3555521469425d884c700aed01b48c4fab50e (https://github.com/FPC-effortless/cdl-attention-experiment/blob/research/cog-math-repair-009-cpu/research/math-repair-009/model.py). They are not exact full current language models. Mask sum-to-one guarantees mixture conservation, not good separation. State reset comparisons reset every 17 frames (272 ms), not a long-duration memory test.

## Actual inference

```
python separate.py mixture.wav HH-derived_real_11.pt --out stems
```

Produces four stereo 16 kHz WAVs. Other checkpoint paths are supported. Input can be mono or stereo; converted to 16 kHz, so high-frequency content is discarded. The waveform reader and OLA buffers use whole-file memory; only model state/chunk processing is streaming. Centered STFT uses 16 ms lookahead plus frame batching. In-memory timing excludes file loading, resampling and writing. The CLI smoke test generated all four files and all 27 checkpoint reload/stream parity checks passed (tolerance 1e-5). No generalization to arbitrary recorded songs is established.

For a practical four/six-stem product using Demucs instead, install optional dependencies in requirements.txt and FFmpeg, then `python pretrained_splitter.py --ui`. This is the carried-forward AUDIO-001 integration; pretrained download was blocked and not requalified here. First run needs internet; verify model and dataset license before commercial use.

`run_*.json`: per-clip results; `summary.json`: aggregate; `verification.json`: serialized checkpoint validation; `spectral_control.json`: exploratory template and oracle comparison; `data_manifest.json`: dataset generation provenance. Audio examples are sample-rendered originals, not actual musical recordings.
