# AUDIO-005 operating guide — recorded music

Canonical issue [#152](https://github.com/FPC-effortless/cdl-attention-experiment/issues/152); review branch PR #153. No real-music fits have been admitted.

## Verified engineering
Actions run 46557075113, job 142334738822: all four exact CPU resume tests passed. Source/optimizer/RNG/crops/gradient/loss/development rows match interrupted vs uninterrupted fixture. Artifact 15444186774 SHA256 7b501b11226850b3f0e1722ae4daf6552393601851c24611374a33fca2b21e68. CPU fixture is not GPU resume evidence.

Kaggle access run 46557075192, job 142334740177 failed closed: credential secrets unavailable. Artifact 15443762938 SHA256 54426817ce3e52f77b24be889fa95ea67b66cfe57017c8c78b15d7d6315bdbbf. No submission. GitHub Actions artifact retention is not permanent custody.

## Credential and dataset gate
Configure a repository secret KAGGLE_API_TOKEN or the legacy pair KAGGLE_USERNAME / KAGGLE_KEY in GitHub Settings > Secrets and variables > Actions. Never commit kaggle.json or tokens or print their values. Configure Actions variables AUDIO_KAGGLE_DATASET (authorized owner/slug), AUDIO_KAGGLE_DATA_ROOT (mounted data root), AUDIO_KAGGLE_DATA_DIGEST (canonical manifest SHA256). Dataset listing is not proof of license or file identity. MUSDB18-HQ is educational/noncommercial without express rights-holder permission; no commercial model qualification or public redistribution. Select only an authorized dataset version.

For the official MUSDB-HQ train/dev directory, build the ordered 86/14 split and dataset digest on an authorized machine:
~~~
cd research/cog-audio/recorded
python make_musdb_manifest.py --root "$DATA_ROOT" --out split.json
python -c 'from train005 import content_manifest,canonical,digest; import pathlib,json,sys; print(digest(canonical(content_manifest(pathlib.Path(sys.argv[1]),json.load(open("split.json"))))))' "$DATA_ROOT"
~~~
Digest includes four stems plus mixture.wav per train/dev track; never open test. This differs from the older builder's stems-only digest.

## GPU calibration launch (explicit authorized execution)
From the research branch checkout, install Kaggle CLI 2.2.5. Auth via secure environment, not command-line credentials. Build one private worker at a time:
~~~
python research/cog-audio/make_kaggle_kernel005.py --owner "$KAGGLE_OWNER" --dataset "$AUDIO_KAGGLE_DATASET" --dataset-version "$DATA_VERSION" --data-root "$AUDIO_KAGGLE_DATA_ROOT" --data-digest "$AUDIO_KAGGLE_DATA_DIGEST" --commit "$(git rev-parse HEAD)" --arm band-U --out /tmp/audio005-u
kaggle kernels push -p /tmp/audio005-u --accelerator NvidiaTeslaT4 --timeout 3600
~~~
Repeat for band-HH, band-GRU, band-GQA only after quota/access review. Record actual kernel/version and status before further processing. The builder embeds exact pinned code, 20 four-second batch-4 updates, strict CUDA and data hash. No automatic submission. It requests private kernel, GPU and no internet. Dataset version metadata in receipt is requested, not proof of mounted version; content digest is the decisive gate. Outputs remain private; retrieve and verify evidence hashes. No public raw audio. Compare measured GPU compute time and memory; establish GPU resume parity before substantive fits. Freeze equal exposure and seed plan after calibration; do not treat 20 updates as a model-quality study.

## Pending
- Secure Kaggle credential availability, authorized dataset + actual mounted content digest.
- Actual GPU execution, GPU resume equivalence, complete-song evaluation and latency.
- 3M/10M true width/depth scaling and parameter-matched controls.
- Import original four ZIPs, complete source and checkpoints into authorized private GitHub custody. Public branch holds byte-exact historical documentation/results available from current attachments, but not every original archive member. Never mark archive custody complete until verified after remote retrieval.
