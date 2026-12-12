# COG-TRANSFORMER-009 — frontend control and diagnostic instrumentation

## New real trained evidence
Seed 17, 245 updates, 2,007,040 target bytes, validation 65,536 sampled bytes, matched ~17M params. Sources: original pilot 48833732447, factorial 48915756645; frontend job 150443354590, FIFO job 150443354474.
| Mode | Validation BPB |
|---|---:|
| GQA | 2.9884596714 |
| GQA+COG frontend | 2.6327658408 |
| Native | 2.5143554632 |
| Hybrid local | 2.5100016149 |
| Hybrid full | 2.5109450258 |
| Hybrid FIFO | 2.5109620306 |
| Hybrid hard assisted | 2.5045598904 |

The frontend recovers 74.34% of the GQA-to-local gap, a descriptive contrast only. Native reduces loss 4.50% relative to GQA+frontend. The four attention variants are close to native at this exposure. No inference of equivalence, causal share or asymptotic quality from seed 17. Stabilized assisted and remaining seeds incomplete.

## Held-out continuation, new rows
Same 16 documents / 8192 suffix bytes per prefix. GQA+frontend BPB at 512/2048/4096/8192: 2.7023544/2.7022696/2.7028646/2.7083295. FIFO: 2.5956281/2.5969042/2.5988466/2.6030723. FIFO with archive cleared: at 2048/4096/8192 2.5969171/2.5988663/2.6031039. Differences +0.00001283/+0.00001971/+0.00003154 BPB. This intervention clears archived KV at the suffix boundary, not the recurrent state or local KV influenced by earlier archive reads; it does not measure all historical use. FIFO cannot establish learned selection advantage. Natural retrieval evidence still missing.

## Trace changes
At each recalled query, record raw scaled cosine score for resident answer blocks, raw scores of natural and oracle selected blocks, minimum rank, gap to weakest naturally selected score, original priors (masked -inf serialized as null), effective attention mass. FIFO has no learned raw score and fields are null. The rank-prior-preserving oracle intentionally reassigns existing confidence weights and is not a naturally calibrated or guaranteed upper-bound score; raw gap makes this distortion visible.
Lifecycle accounting classifies each original answer block as local, resident, FIFO-evicted or future/not yet written, using contiguous FIFO identity and checking actual bank length and block alignment. No skipped writes exist in this implementation. This is geometry-based provenance, not an event trace for arbitrary future retention policies. Degradation is explicitly not measured; semantic value cannot be inferred from storage residency. Current implementation assumes uninterrupted prefix and nonempty archive during traced prompts.

## Storage policy
remote-required is the default; authenticated private read/write canary, remote round-trip verification at save boundaries. Explicit ephemeral-smoke is capped at 16,384 requested training bytes and forbids resume; does not require credentials and does not claim persistent output. Existing direct train.py remains research/reference entrypoint, not a security boundary. Qualification 48922555649 tests missing credentials rejection, local smoke, oversize rejection, full state copy and trace on real questions. No further full fits launched; private HF access and GPU unavailable.

## Decision rule
Keep native as principal candidate and local/assisted as controls until the paired three-seed matrix and real retrieval tests finish. Report seed-wise BPB differences and 95% paired t intervals; absence of significance is not noninferiority. Predeclare a practical BPB margin and retrieval effect threshold before examining remaining seeds, with sample size chosen for desired precision. Archive-only evidence distances 768/1024 are primary. Separate evidence lift and archive intervention, and stratify by actual residency. Measure inference on the same hardware, optimized GQA, fixed VRAM and latency target. No production decision from the current pilot.
