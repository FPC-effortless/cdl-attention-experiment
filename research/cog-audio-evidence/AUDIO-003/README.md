# COG-AUDIO-003 — band-local stereo separation and classical-neural fusion

Research only, not a qualified music stem splitter. Four instrument classes (bass, guitar, piano, drums), no vocals. All clips are original procedural arrangements rendered from TimGM6mb at 16 kHz stereo (2.048 s); not real recordings. No commercial licensing clearance is asserted. Held-out patch programs may share underlying soundfont samples. The patch families were already studied in AUDIO-002; development and final arrangements use fresh seeds. Only 240 training clips, 240 updates per fit, 350k params, three fit seeds; no convergence or large-model claims. CPU-only because CUDA was not available, recorded-music access failed DNS. The original parent training dataset was regenerated using the same generator/seed and installed soundfont (new .npy format); the original .npz digest was not re-established. Parent 60-step checkpoints were copied from AUDIO-002 and tested on the new final panels. COG-derived modules are AUDIO-001/002 continuous-input adaptations of REPAIR-009, not the current full language model. New band front end bundles frequency-local encoding, local decoder skip and explicit stereo magnitude cues; contribution of each factor is not independently identified.

## Reproduce

Install Python, numpy, scipy, soundfile, torch; system dependencies libfluidsynth and `/usr/share/sounds/sf2/TimGM6mb.sf2` (Debian timgm6mb-soundfont). Dataset not included; prepare.py regenerates five splits and memmapped spectral training files (~1.1 GiB). Verify `data_manifest.json` and soundfont digest. See `protocol.json` and `evaluation_addendum.json` for the planned comparison; parent evaluation was added after development training started but before test evaluation. The first shell command to trigger fusion failed from bad quote escaping before evaluation began; reran directly. No fits were lost. Final held-out panels were generated up front, not used for parameter optimization or alpha selection. Code writes the development-selected blend before evaluating them. Paired bootstrap intervals are exploratory, with only 3 seeds and 48 arrangements per panel; not corrected for multiple comparisons or independent patch families.

```bash
python prepare.py
python run003.py --seed 11
python run003.py --seed 23
python run003.py --seed 37
python fusion003.py
python aggregate003.py
```

Use `python separate003.py INPUT.wav --out stems` to run the development-selected model/alpha, seed 11; specify `--arm band-U --raw` for the band-local Unified COG without templates. Files are resampled to 16 kHz and split into overlapping independent 2.048-second chunks, not carried state across the entire file. Read/write buffers are whole-file. Mixture reconstruction is guaranteed by real masks summing to one and weighted overlap-add, not a quality guarantee. All 18 checkpoints are fresh-trained; `parents/` are three original saved controls. `templates.pt` stores the training-only dictionary. Template timing is batched, excluding STFT/iSTFT; neural timing is single-clip in-memory end-to-end excluding I/O/resampling. Runtime is not a mobile-device latency benchmark. The architecture checks compare chunked and full masks for one clip per seed/panel, not full real-time audio operation.

`summary.json`: aggregate and paired comparisons; `test_results.json`: per-clip scores and verification; `selection.json`: development selection scores; `run_*.json`: per-fit training and development metrics; `*.wav`: original procedural examples, true stems, and estimated stems. Audio sample licenses not established for commercial use. No deployment, source-control write or persistent library upload claimed.
