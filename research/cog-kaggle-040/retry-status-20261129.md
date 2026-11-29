# COG-040 Kaggle retry, 2026-11-29

The retry reached GPU training. Notebook: https://www.kaggle.com/code/eweewee2/cog-retrieval-scale-040

Versions 3 (script) and 4 (notebook) both started and verified 18 input hashes with two Tesla T4 GPUs per session. Version 4 was submitted after interpreting an earlier version-1 NotJSONError as a format problem. Subsequent live logs establish version 3 also trains successfully, so both sessions duplicate the same six-model campaign. These are NOT independent experimental replicates and must not be counted twice.

At this status capture, version 3 seed 9503 GQA completed epoch 14 and HH/COG completed epoch 12. Epoch 10 development results agree exactly across versions: GQA paired 505/512, strict 497/512, 12 query errors, 0 absent outputs; HH paired 494/512, strict 478/512, 24 errors, 15 absent outputs. GQA epoch 10 took 72.07s in version 3; HH took 109.29s. These are development metrics, not final audit results.

Both use the existing private cog-retrieval-scale-040-inputs dataset. The launcher queues HH and GQA for seeds 9503, 9517, 9533, continuing original nine-pass checkpoints through epoch 18 at learning rate 0.0005, with unchanged campaign protocol. Version 4 notebook source was committed at 2527d2073c70f10c07fe6ede72dc3b46ead27c46.

Cleanup remains pending: retain version 3 and cancel version 4. The installed public SDK exposes cancellation only by kernel_session_id. GetKernel and GetKernelSessionStatus did not return that identifier; live logs endpoint proxies by slug/version without exposing it. No guessed session ID was used and no unrelated session was cancelled. The browser is not signed in, and the private notebook page is inaccessible there until authentication. A secure sign-in is being requested to stop the duplicate through Kaggle UI.

No final audit results or six-model completion are claimed. Download and verify surviving final outputs before drawing conclusions. Do not relaunch another GPU session merely because cleanup is pending.
