# COG consolidation S0 — Recovery, contextual routing and factual revision

**Status: HOLD for both proposed new candidate IDs.** This archive contains historical control replays, not two current release checkpoints. Recovery did not identify either release. No new training.

## Provenance

[ALG-DISCOVERY-001 source](https://github.com/FPC-effortless/cdl-attention-experiment/tree/8fd7a0b131962bbfbd2daccc6b503929bbb94941/research/algorithm-discovery-001), [completed training run](https://github.com/FPC-effortless/cdl-attention-experiment/actions/runs/46074474292), [REPAIR-009 parent source](https://github.com/FPC-effortless/cdl-attention-experiment/blob/99a97c1b2ff9c669f4e45356b02083d3bc29a621/research/math-repair-009/model.py). Exact eight safetensors restored and strict loaded. Six ALG terminal model receipts matched corresponding validation receipt source/data/order/weights. Data corpus bytes not restored; model exports and receipts, not full optimizer archives, included. Validation measurements recovered from historical 24-fit campaign. Seed 9001 only for factual cold probe.

## Results

| Arm | 256-way exact /1024 | Digit-only /1024 | Query-only digit /1024 | Strict family /256 | Mean historical validation BPB (4 seeds) |

|---|---:|---:|---:|---:|---:|

| REPAIR009-HH | 0 | 119 | 130 | 0 | — |

| REPAIR009-U | 0 | 120 | 112 | 0 | — |

| HH | 0 | 120 | 130 | 0 | 1.77145 |

| A0 | 0 | 127 | 130 | 0 | 1.80401 |

| local_joint | 0 | 119 | 122 | 0 | 1.76904 |

| context_role | 0 | 126 | 123 | 0 | 1.76832 |

| context_address | 0 | 132 | 124 | 0 | 1.77197 |

| context_joint | 0 | 139 | 135 | 0 | 1.76761 |



All eight models failed every unrestricted family. Restricted predictions near chance. GQA also fails; this is a cold task-competence/prompt-fit screen, not proof of architecture weakness or superiority. No repair selected, no candidate trained, no new official language/ARC test. No scientific noninferiority claim. The later contextual-routing family is the first family screened; other repair families remain outstanding.

## Replay

Install PyTorch 2.10.0 CPU, safetensors. From archive root run `python eval_screen.py REPAIR009-HH REPAIR009-U HH A0 local_joint context_role context_address context_joint`. It verifies the 53 frozen input pins before scoring. The original `panel.json` is preserved. Every original weight pin and 8,192 prediction totals were recounted. Raw log probabilities and predicted bytes are stored in `*-screen.json`.

## Continue

See `NEXT_ADMISSION.md` and `RELEASE_REGISTER.json`. New candidates remain unassigned. Train and qualify the same factual skill across matched architectures; test language noninferiority and choose Standard on development with fresh confirmation; derive Thinking from the exact chosen Standard with raw demonstrations and no task solver. Autonomous discovery mandatory.
