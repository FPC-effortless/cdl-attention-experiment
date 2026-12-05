# COG-FIDELITY-001: fixed sharding contains some interference but does not qualify

All 12 fits completed on molab's NVIDIA RTX PRO 6000 Blackwell Server Edition,
PyTorch 2.11.0+cu130. GPU shutdown verified. Notebook (hosted copy in the private archive).
Three paired seeds (107, 113, 127); 480 updates per fit with batch 24 five-view
families, alternating loads. Each strict family requires all ten answers:
two observed spellings queried across unrelated, relevant, both, and
two reversed-order correction histories.

## Strict results on held-out spellings

Each panel has 384 families, evaluated by all three seeds. Pooled counts use
1,152 seed-family evaluations, not 1,152 independent histories. Same and
cross are separate strata selected by the two queried names' fixed bank hash,
not paired counterfactuals of bank assignment.

| Arm | 8 same | 8 cross | 16 same, by seed | 16 cross, by seed |
|---|---:|---:|---:|---:|
| Shared delta | 937 | 938 | 633 (205, 204, 224) | 605 (198, 206, 201) |
| Four-bank delta | 660 | 900 | 472 (160, 161, 151) | 628 (213, 207, 208) |
| Narrow recency-aware attention | 1152 | 1151 | 1129 (380, 372, 377) | 1130 (378, 373, 379) |
| Exact-address slots, learned payload/readout | 1152 | 1152 | 1152 (384, 384, 384) | 1152 (384, 384, 384) |

At 16 records, sharding changed strict accuracy from 54.9% to 41.0% on the
same-bank panel and from 52.5% to 54.5% on the different-bank panel. The small
cross-bank gain at 16 is not universal: at 8 it went from 81.4% to 78.1%.
Both delta operators carry 512 bytes. The four-bank operator protects other
blocks mechanically, but cuts the number of key dimensions available within
each block. That is a plausible explanation for the degradation, not a
separate causal isolation of width versus routing.

| Arm | 16 same: original fact persists / unrelated fact persists after target correction / both orders, both roles | 16 cross: same three fields |
|---|---|---|
| Shared delta | 868 / 898 / 850 | 862 / 849 / 810 |
| Four-bank delta | 738 / 767 / 680 | 820 / 881 / 881 |
| Narrow attention | 1142 / 1138 / 1137 | 1141 / 1142 / 1140 |
| Exact-address neural slots | 1152 / 1152 / 1152 | 1152 / 1152 / 1152 |

Exact slots learn payloads and readout but copy the literal five-character
spelling for addressing and use exact equality; they do not learn aliases or
semantic identity. Their active parameter count is only 344, versus 3,897
for each delta variant and 3,898 for attention; all allocate 3,899.
A deterministic same-input, 96-byte raw-value dictionary passed the 10,240
held-out views in preflight (a separate set from the reported training-run
panels). Owing to the typed interface, these controls do not show general
language understanding. Shared delta is an operator-level control, not the
historical COG-021 checkpoint; narrow attention is not a full Transformer.

## GPU cost at 16 facts

Medians across seeds of per-fit median synchronized eager complete-request
latency in milliseconds. This includes address handling, writes and both
reads. Inputs were already device-resident; these are not optimized kernels.

| Arm | Logical carried bytes | Batch 1 | Batch 32 | Batch 128 |
|---|---:|---:|---:|---:|
| Shared delta | 512 | 1.085 | 1.136 | 1.135 |
| Four-bank delta | 512 | 1.271 | 1.335 | 1.313 |
| Narrow attention | 1746 maximum | 0.341 | 0.364 | 0.358 |
| Exact-address neural slots | 592 | 2.229 | 2.152 | 2.156 |
| Exact raw lookup | 96 | 2.149 | 2.039 | 2.077 |

Attention materializes 18 frames including padding; this byte count is
specific to the reference and not total GPU use. The hashed reference masks
a full matrix and does not measure chip traffic, area, or energy. The
sharded candidate failed both accuracy and latency criteria. Exact-address
slots had the strongest strict learned-payload result and used about a third
of attention's logical carry, but took about 6.5x the batch-one time of
narrow attention in this eager implementation. Do not promote either as
a general replacement for attention.

**Decision:** stop fixed four-bank sharding at this budget. Keep the 96-byte
literal dictionary as the lower bound and exact-address slots as an
interference-free control. Before scaling, test whether identity protection
can carry through a changed spelling or grounded alias without supplying a
name map; separate that upstream test from the write/read mechanism and its
optimization. No existing checkpoints were loaded and nothing was published
to GitHub.

Notebook JSON SHA-256: `9ba4399d501f427868c143541a95ad01c3dc37ca2ac4929420afc0c613b1afe1`.
Embedded fidelity.py SHA-256: `50b1cd8a34094ace04bd58127e55608be0c58f485ff0dce3cee7852fec2f10c5`.
This is a summary, not the complete raw notebook JSON.
