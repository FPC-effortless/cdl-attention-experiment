# COG-LR-002: learned contextual acquisition and structured composition

Completed CPU single-seed pilot; no new trainable parameters in HH/U. Exact REPAIR-009 seed-9001 parent source/weights SHA256 verified.

## Training and evaluation
All six arms: 320 updates × 32 independent episode presentations = 10,240 per arm, 61,440 total; one-hop only; full 256-byte answer cross-entropy. Aux arms receive role/key/value and per-slot supervision. 512 fresh serialized examples per depth 1–7 per arm. Auxiliary models additionally evaluated on 3,584 non-bijective graph examples each. All checks derived from per-episode records; same paired test inputs across primary arms.

| Arm | Parameters | One-hop direct | All-depth direct | Typed |
|---|---:|---:|---:|---:|
| A0_plain | 1,077,024 | 70/512 | 513/3584 | N/A |
| GRU_plain | 1,077,048 | 68/512 | 488/3584 | N/A |
| HH_aux | 1,077,504 | 512/512 | 512/3584 | 3584/3584 |
| HH_plain | 1,077,504 | 65/512 | 524/3584 | 453/3584 |
| U_aux | 1,076,268 | 512/512 | 512/3584 | 3584/3584 |
| U_plain | 1,076,268 | 66/512 | 511/3584 | 453/3584 |

Both aux checkpoints: 3,584/3,584 on typed recurrence, 3,584/3,584 full bank maps in each of two layers, 2,414/2,414 correct paired changed-target counterfactuals, 3,584/3,584 reordering, zero correct with wrong effort (hop+1) on cycles. The original direct decoder predicts the one-hop result and gets zero on hop 2–7.

## Non-bijective graph extension
| Method | HH | U |
|---|---:|---:|
| typed | 3584/3584 | 3584/3584 |
| direct | 1696/3584 | 1696/3584 |
| raw_loop_1 | 1696/3584 | 1696/3584 |
| raw_loop_4 | 434/3584 | 674/3584 |
| soft1.0 | 2452/3584 | 2471/3584 |
| soft0.25 | 3584/3584 | 3584/3584 |
| soft0.1 | 3584/3584 | 3584/3584 |

## Limitations
Zero exact serialized input overlap, but 3,106/3,584 primary test graph identities occurred in training. Non-bijective graphs were structurally out of distribution. Synthetic fixed-format graph task, one training seed, eight slots and eight node symbols, no unconstrained output for typed read. Iteration count supplied by caller; no adaptive learned stopping. Explicit hard lookup/decoder composition is engineered, not emergent free-form reasoning. Soft propagation is an engineered continuous probability-state recurrence, not the original hidden-state feedback mechanism. Original feedback evaluated on checkpoints not trained for that loop. GRU and GQA A0 are from-scratch answer-only calibration, not warm-start or auxiliary-supervision-matched. Thus no cross-architecture superiority claim or ARC-AGI replication. No timing/FLOPs comparison certified; concurrent training wall times are logged only. No remote upload, PR, merge or deployment.

## Reproduction
Archive root includes `cog_lr_002` experiment and `cog_lr_001` source/parent weights required by the script. Install torch, numpy, safetensors; from `cog_lr_002`, run `python experiment.py train HH aux`, then `python experiment.py eval HH aux`, and analogously U, HH plain, U plain, A0 plain, GRU plain. `python extension.py HH` and `python extension.py U` rerun extension. `python validate.py` verifies results from per-episode records and exact input overlap. Training environments may yield small numerical differences. All completed checkpoints included.
