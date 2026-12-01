# COG-AUDIO-004 — timbre diversity and spectral augmentation

Research, not a qualified commercial separator. `protocol.json` was written before the fitting stage. Three band-local backbones (Unified COG continuous-input adaptation of REPAIR-009, GRU, grouped-query attention), three training modes, three seeds, 240 AdamW updates with batch 4, ~350k parameters. Original data uses recovered AUDIO-003 training arrays (wave SHA matches its manifest); diverse data uses the same number of original procedural arrangements with a wider pool of GM sample patches. Diverse+augmentation transforms the complex spectra of each source independently with smooth EQ, gain and stereo-balance multipliers before summing. This is spectral augmentation, not necessarily exactly STFT-consistent waveform augmentation. Original vs diverse also changes the realized timbre/arrangement distribution; a patch-pool effect, not a paired change to each waveform. Patch holdout does not guarantee disjoint underlying samples; all sounds come from the same TimGM6mb soundfont. Keyboard category includes non-acoustic piano patches. 16 kHz stereo, 2.048 seconds; not real recordings or vocals. Original fits recompute mixture via sum of source STFTs rather than a separate STFT of summed waveform (minor floating-point differences from AUDIO-003). Test panels use fresh arrangement seeds, and the novel-OOD panel uses GM programs not used in prior studies. No final-test tuning. Fixed 50/50 template blend inherited from AUDIO-003, with equal-size NMF dictionaries per data pool (augmented mode shares diverse dictionary); no learned fusion. Three fit seeds and 48 arrangements per panel are insufficient for general conclusions; bootstrap intervals exploratory, not corrected for multiple comparisons, and do not account for independent soundfont families. No external real music or commercial licensing clearance. CPU only; CUDA unavailable, DNS resolution failed for Zenodo/GitHub/Kaggle/Hugging Face. No repo writes, deployment or persistent Library upload claimed.

## Reproduction

Extract archive to `cog_audio_004/` with `cog_audio_003/` sibling. Python with torch, scipy, numpy, soundfile; system libfluidsynth and `TimGM6mb.sf2` installed at `/usr/share/sounds/sf2/TimGM6mb.sf2`. See `environment.txt`, `soundfont_license.txt`, `train_manifest.json` and `test_manifest.json`. Arrays are omitted from the ZIP due to size. `recover_original.py` reconstructs missing original train arrays and checks SHA against recorded digests (same environment needed); it checks existing original arrays if present. Then:

```bash
python recover_original.py
python prepare004.py
bash campaign.sh
python prepare004.py --test
python eval004.py
python aggregate004.py
```

`campaign.sh` executes three seeds concurrently for each arm/mode (CPU); `train004.py` supports running one arm/seed/mode separately. Test evaluation is gated on all 27 fit records and checkpoints being present. `test_results.json` includes per-clip source SI-SDR, ordinary SDR, mixture reconstruction and chunk equivalence; `summary.json` aggregates and includes paired comparisons. Sample WAVs are from one fixed held-out arrangement, seed 11, rather than selected by quality.

## Separate 44.1 kHz recorded-music pipeline

`recorded_train.py`, `make_musdb_manifest.py`, `recorded_separate.py` implement a new matched, stereo 44.1 kHz, 2048-point FFT and 512-sample hop band-local model for bass/drums/other/vocals. Uses a user-provided MUSDB-HQ-style WAV directory (official train/validation split, no test during fitting). The models are fresh-trained, not warm-started from the incompatible 16 kHz instrumental heads. These runners passed one-step training/evaluation smoke tests and overlap-add reconstruction tests on generated artificial fixtures on CPU only (`recorded_smoke.log`, `separate_smoke.log`). GPU execution, long-training stability and real-music separation are not validated. Checkpoints include optimizer/RNG but no resume CLI is implemented. Inference is offline overlapping independent chunks; it uses whole-file buffers and resets state per chunk. No live streaming claim. Validation SI-SDR averages active sources in fixed random crops, not an official full-song MUSDB/Museval score. Full-track evaluation and data rights must be established separately. MUSDB-HQ: https://zenodo.org/records/3338373 (educational, commercial permission required); official split https://github.com/sigsep/sigsep-mus-db/blob/master/musdb/configs/mus.yaml.

Example GPU research invocation after obtaining authorized data (10,000 steps is a proposed initial schedule, not a validated training budget):

```bash
python make_musdb_manifest.py --root /path/to/musdb-hq --out split.json
python recorded_train.py --root /path/to/musdb-hq --manifest split.json --arm band-U --seed 11 --params 1000000 --steps 10000 --batch 4 --seconds 4 --device cuda --out results/U_11
python recorded_separate.py recording.wav --checkpoint results/U_11/step_10000.pt --out stems --device cuda
```
Repeat with `band-HH`, `band-GRU`, `band-GQA` and paired seeds 11, 23, 37. The runner does not acquire data, submit Kaggle jobs, or establish training adequacy. Do not distribute models/data commercially without appropriate rights. Model comparison should include a strong public pretrained separation reference and full-track evaluation, as well as live latency and memory on target devices.
