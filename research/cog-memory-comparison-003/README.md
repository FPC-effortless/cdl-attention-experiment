> **Final results available:** all four matched fits completed. Independent memory reads and pair comparisons are effectively tied; pair comparisons cost more. See [the completed study and diagnostics](COG_Memory_Comparison_003_Final_Report.md). The text below preserves the implementation and submission record.

# Native COG memory comparison 003

Implements the attached four-read memory-comparison proposal inside COG's existing HH blocks. The old FFNs and write equations remain intact. No growing token cache or separate sequence architecture is added.

**Status: local correctness, resource measurements and restart checks passed. The user explicitly approved the private Kaggle experiment, and version1 was submitted once (kernel ID148964535). The provider reports RUNNING. No learned improvement is established; actual steps and results must be read from execution evidence.**

Read `COG_Memory_Comparison_003_Report.md` for the mathematical operation, measured costs, controls and limits. `launch/LAUNCH_RECEIPT.json` records the accepted version and URL; approval history and the fixed run plan are preserved beside it. A queued/running provider status alone does not prove optimizer updates.

## Layout and reproduction

Keep implementations 001 and 002 as siblings. Workspace/download names are `cog040_native_sparse_impl` and `cog040_native_sparse_002`; Git repository names are `cog-native-sparse-001` and `cog-native-sparse-002`. The small evidence archive includes their source dependencies. Source checkpoint identity is enforced; obtain the unchanged seed-8242 model from the existing replication archive documented in implementation 001.

Tested local runtime: Python3.12, PyTorch2.5.1+cpu, NumPy2.3.5. Corpus reconstruction used tokenizers0.21.4. The proposed Kaggle job must pass its separate CUDA preflight; no GPU compatibility is claimed before that gate runs.

```bash
cd cog040_memory_compare_003
python test_multiread.py
python test_comparison.py
python test_factorization.py
python test_train_protocol.py
python check_model.py --checkpoint /path/to/cog-8242.resume.pt
```

`measure.py` records zero-endpoint development loss, retained backbone saved tensors and CPU timings. Its default checkpoint/data paths match the recorded workspace; adapt those paths before rerunning elsewhere. The data is supplied separately in the exact Full-003 training-tape archives, with restoration instructions and hashes. Do not put the large reconstructed tape or credentials into Git or the small source bundle.

## Inference

```python
import torch
from model import load_reference, extend
from serving import advance, load_fit
base, _ = load_reference('/path/to/cog-8242.resume.pt')
model = extend(base, mode='pairs').eval()  # new branch starts at zero output
with torch.inference_mode():
    logits, state = advance(model, prompt_ids)
    logits, state = advance(model, next_token_ids, state)
# When an actual fit exists:
# model, identity = load_fit('/path/to/pairs-9401.resume.pt', '/path/to/cog-8242.resume.pt')
```

The serving handoff keeps the verified state compaction from 002. Replacing the old state reference permits unused scan storage to be released. This does not detach training history or change state capacity.

## Training protocol

The ready first study uses four arms (`original`, `independent`, `pairs`, `wider`), one common pretrained seed8242 checkpoint, and continuation-order seed9401. Each arm has8192 steps ×4096 targets =33,554,432 additional targets. All parameters train under a fresh, identical AdamW recipe. It is not the complete24-fit study or an attention/GRU superiority comparison.

Example configuration, **not an instruction to launch without the required approval**:

```bash
python train.py --arm pairs --checkpoint /path/to/cog-8242.resume.pt \
  --data /path/to/verified-packed-data --out /path/to/new-fit \
  --seed 9401 --device cuda:0 --threads 2 --total-steps 8192 \
  --until 2048 --pair-projection factorized --retain-every 1024
```

`--until` is a resumable stage boundary, not a new learning-rate budget. Fit identities bind source, data, configuration and runtime; restart with changed identities is rejected. Each retained milestone has the exact exposure recorded. Partial runs remain partial. Never reuse the temporary three-step engineering checkpoints as scientific starts.

The final evaluator is separate: it requires all four complete matched fits before loading the reserved final panel. Merely reaching a useful development score does not open that panel. The private launcher respects fixed wall-time limits and keeps uncompleted receipts rather than claiming full-budget results.

## Evidence boundaries

`model_checks.json`, comparator/multiread/factorization tests and `restart_checks.json` are engineering evidence. `measurements.json` establishes initial quality identity and local costs. The small source package excludes credentials, raw downloaded text, the large training tape and reserved final arrays. Recovery manifests and hashes remain available. The exact tape is saved separately so later work does not need to reconstruct it again.

The recovered paper-style proposal is retained as `PROPOSAL.txt`. Read it as a hypothesis; this implementation's actual operations, measured overhead and untrained status govern current claims.

Exact reconstructed training data: [part1](https://chatgpt.com/library?file_id=libfile_fde3_f-80854b14068081918a5b819ad2de4ef2_d6ad6c4f86c88191a55fed20a976a353&account_id=personal), [part2](https://chatgpt.com/library?file_id=libfile_fde3_f-733a4965cfd481919bbb4815c00b979f_d6ad6c4f86c88191a55fed20a976a353&account_id=personal). Both archive streams were decompressed and independently hash-verified through the final concatenated tape hash. `training_recovery/TAPE_CUSTODY.json` and `TAPE_ARCHIVE_CHECK.json` preserve the receipts. Access to these data files follows the owner's existing permissions.
