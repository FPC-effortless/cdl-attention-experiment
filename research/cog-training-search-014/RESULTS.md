# Results

Longer comparison uses 384 updates. Each architecture has 960 audit episodes and 60 binding grids pooled across three seeds.

| Arm and recipe | Revision episodes | Binding grids | Reworded episodes | Sampled BPB | Strict by seed |
|---|---:|---:|---:|---:|---|
| C parent | 128/960 | 20/60 | 121/960 | 18.187 | [0, 106, 22] |
| C matched | 277/960 | 26/60 | 242/960 | 17.133 | [0, 218, 59] |
| C selected | 366/960 | 26/60 | 314/960 | 4.350 | [0, 283, 83] |
| GQA parent | 16/960 | 41/60 | 17/960 | 18.060 | [8, 5, 3] |
| GQA matched | 114/960 | 47/60 | 132/960 | 16.765 | [62, 37, 15] |
| GQA selected | 81/960 | 51/60 | 95/960 | 4.597 | [62, 0, 19] |
| GRU parent | 0/960 | 0/60 | 0/960 | 18.520 | [0, 0, 0] |
| GRU matched | 0/960 | 0/60 | 5/960 | 19.326 | [0, 0, 0] |
| GRU selected | 0/960 | 0/60 | 2/960 | 4.276 | [0, 0, 0] |
| COG recovery curriculum | 210/960 | 22/60 | 171/960 | 4.420 | [0, 152, 58] |
| COG interpolation | 372/960 | 26/60 | 335/960 | 4.356 | [0, 290, 82] |

The independent 65,536-byte prose panel uses the same windows for every seed and checkpoint.

{'parent': 18.0623, 'interpolated': 4.3876, 'selected': 4.3799, 'matched_ce': 17.0511, 'recovery': 4.466}

## Stress and rollback

Counts are strict revision episodes out of 960. The rollback starts with the selected checkpoint and restores only the listed group to its parent value.

- parent: {'normal': 128, 'delay1': 127, 'neutral1': 103, 'load1': 80, 'delay2': 126, 'neutral2': 105, 'load2': 37, 'names': 0, 'aliases': 14}
- selected: {'normal': 366, 'delay1': 347, 'neutral1': 256, 'load1': 149, 'delay2': 349, 'neutral2': 229, 'load2': 76, 'names': 0, 'aliases': 2}
- rollback: {'block_other': 318, 'combine': 340, 'emb_norm': 310, 'local': 278, 'read_address': 351, 'side': 360, 'write': 340}

## Matched depth controls

Same seed, training examples, recipe and 96 updates. Both start from archived language-and-retrieval parents.

- 1m (1,077,494 parameters): 0 to 1 of 320 revision episodes.
- 10m (9,999,932 parameters): 0 to 0 of 320 revision episodes.

## Stalled seed

COG seed 9731 won 0/320 strict audit revisions with the development-selected initialization rewind (first_block). Its no-rewind control scored 0/320. All four curriculum recipes and five initialization settings are retained in the evidence archive.
