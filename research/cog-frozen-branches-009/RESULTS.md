# Branching identical histories

Counts of strictly correct held grids across three seeds. Every column in a row evaluates the same frozen weights. There are 192 model–grid evaluations per column.

| Architecture | Prior training | Before suffix | Blank | Third record | Rumor | Blank→record lost / gained | Blank→rumor lost / gained |
|---|---|---:|---:|---:|---:|---:|---:|
| C | delay | 61 | 62 | 27 | 21 | 37 / 2 | 42 / 1 |
| C | record | 18 | 16 | 5 | 6 | 13 / 2 | 13 / 3 |
| C | rumor | 27 | 27 | 13 | 5 | 15 / 1 | 23 / 1 |
| GQA | delay | 37 | 56 | 44 | 40 | 12 / 0 | 17 / 1 |
| GQA | record | 10 | 40 | 42 | 35 | 7 / 9 | 10 / 5 |
| GQA | rumor | 24 | 53 | 51 | 53 | 11 / 9 | 5 / 5 |
| GRU | delay | 0 | 0 | 0 | 0 | 0 / 0 | 0 / 0 |
| GRU | record | 4 | 4 | 7 | 4 | 0 / 3 | 2 / 2 |
| GRU | rumor | 2 | 1 | 2 | 4 | 0 / 1 | 0 / 3 |

## Recoverability

Mean cross-validated single-answer accuracy on all 72 grids per seed. Each reader knows either the queried name or its source-record position. Values are percentages for before / blank / record / rumor. GQA preserved its prefix keys and values exactly on every branch.

| Architecture | Training | Name reader | Position reader | Shuffled-label name reader |
|---|---|---|---|---|
| C | delay | 88.2 / 84.5 / 85.1 / 79.5 | 99.2 / 97.9 / 95.7 / 92.1 | 22.2 / 22.8 / 24.1 / 24.7 |
| C | record | 95.8 / 95.6 / 90.9 / 86.6 | 99.4 / 97.0 / 87.5 / 88.9 | 22.0 / 20.6 / 25.1 / 23.4 |
| C | rumor | 88.7 / 84.6 / 78.4 / 74.0 | 92.7 / 87.2 / 70.5 / 69.1 | 24.5 / 22.6 / 25.1 / 25.8 |
| GRU | delay | 62.5 / 48.3 / 32.4 / 30.1 | 77.9 / 68.3 / 55.2 / 52.5 | 23.0 / 22.6 / 23.1 / 24.7 |
| GRU | record | 72.0 / 57.9 / 52.8 / 48.8 | 78.6 / 62.3 / 44.1 / 41.9 | 25.2 / 23.5 / 22.9 / 22.9 |
| GRU | rumor | 68.4 / 57.3 / 44.8 / 43.8 | 79.1 / 79.4 / 57.3 / 57.8 | 24.5 / 24.3 / 25.9 / 24.4 |

## COG state interventions

Counts after replacing one component of the factual branch with the blank branch's corresponding state, before the identical question. Hybrid states can be outside the natural distribution.

| Prior training | Branch | Actual | Blank fast | Blank protected | Blank background | Blank slow | Blank tail |
|---|---|---:|---:|---:|---:|---:|---:|
| delay | record | 27 | 28 | 27 | 60 | 30 | 27 |
| delay | rumor | 21 | 22 | 21 | 59 | 21 | 21 |
| record | record | 5 | 8 | 5 | 14 | 5 | 4 |
| record | rumor | 6 | 6 | 6 | 14 | 6 | 5 |
| rumor | record | 13 | 14 | 13 | 19 | 13 | 13 |
| rumor | rumor | 5 | 9 | 5 | 18 | 5 | 5 |

## Do lost answers remain recoverable?

For the three blank-trained COG seeds together, native answers lost 37 formerly correct grids after a third record and 42 after a rumor. A name-informed reader fitted on other grids under the same corruption recovered all four answers on 34/37 and 32/42 respectively. A reader trained only on blank states recovered 23/37 and 13/42. Changing the suffix affects the accessibility and sometimes the encoding of retained facts. Decoders have access to the requested name as side information; they do not reproduce autonomous inference.

Seed 9743 originally solved 51/64 blank grids and lost 30 with a third record and 35 with a rumor. For this seed, swapping just layer one's continuous background state between the natural branches exchanged the exact sets of correctly answered held grids, in both directions. Swapping layer two alone left the strict counts at 21/64 and 16/64. At seed 9769 a first-layer blank-state transplant yielded partial recovery, from 6 to 9 and 5 to 8, against a blank result of 11. Seed 9731 solved no blank grids.

## Which update did the damage?

A final intervention suppressed only the first layer's background-memory change at one byte of the suffix, leaving the other state components from the natural run and processing every remaining byte normally. All 12 suffix positions were tested. On blank-trained seed 9743, skipping the update at the *digit* (zero-based byte 9) restored the exact blank success sets for both competing suffixes, 21→51 for the official record and 16→51 for the rumor. Suppressing any other single byte yielded at most 21 and 16 respectively. On seed 9769 the same digit intervention yielded 6→9 and 5→8. Seed 9731 had zero successes in these conditions. In these templates the suffix digit is always dispensable for the requested answer. A policy of skipping these writes has not been tested on necessary new facts or legitimate authoritative revisions.

The intervention identifies one causal update site for retrieval interference in these frozen checkpoints. It does not prove that target information was erased from the entire model, or uniquely identify key collisions, excessive write strength, and read-query alignment as the mathematical cause of the update's downstream effect.
