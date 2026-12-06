# COG-QA-CURVE-001: GPU collection outcome

MoLab verified the exact packed WikiText inputs. The last observed native parent replay line was optimizer step 100 (of 1,200); this is an observation, not a claim about the exact step at termination. The service then reported: “Your sandbox stopped responding and was reclaimed.”

One supported relaunch was used to inspect custody, without restarting training. The replacement runtime had no original log, no reproduced parent files for either arm, no QA receipts and no rolling QA checkpoints. Neither replayed parent passed a GPU fingerprint check before the interruption. No GPU QA measurements, model comparison or new architecture claim follow from this attempt. The original parent archives outside MoLab are unaffected.

The local frozen pretraining checkpoint baseline completed native COG only: 0/192 exact with correct evidence, 0/192 with no evidence and 0/192 with the fixed substituted-evidence probe. The CPU receipt SHA-256 is `f8f6f5b08b39acbfc76ac26ddd3810bb95acb4b07773576ccc9b59b037929d15`. This is a single-arm, step-zero baseline, not a training result. No exact attention baseline on the 192-case panel was recovered in this pass.

Next execution should stage the original verified parents into the GPU job first, rather than spending the session rebuilding them. Retain the locked [training protocol](CURVE-PROTOCOL.md), paired budget measurements and rolling optimizer checkpoints. No duplicate GPU job was launched by the collector.
