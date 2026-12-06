# COG-QA-CURVE-001 — recovered results and next decision

Both models started from the exact original checkpoints. At 240 optimizer updates (960 distinct real SQuAD 1.1 training questions), scores and raw receipts were verified for both. After MoLab reclaimed the session, the replacement kernel exposed only attention snapshots among this run's saved artifacts. We extracted the receipt without executing Python pickle code: parse the cached container, match its embedded SHA-256 against the payload, load tensors with `weights_only=True`, verify experiment hash and panel identities, and recompute all reported counts and F1 from the downloaded per-question rows.

| Distinct supervised training questions | Evaluation | Native COG exact | Matched attention exact |
|---:|---|---:|---:|
| 0 | 192 fixed development examples, correct evidence | 0/192 | 0/192 |
| 960 | Same 192 examples, correct evidence | 0/192 | 0/192 |
| 3,840 | Same 192 examples, correct evidence | Not recovered | Not recovered |
| 10,088 | Same 192 examples, correct evidence | Not recovered | 0/192 |
| 10,088 | Remaining official development subset, correct evidence | Not recovered | 0/862 |

At 2,522 updates, attention's mean train loss in its last interval was 1.6258 nats versus 1.8857 over the first 240 updates. Token F1 with correct evidence on the fixed 192 questions decreased from 1.59% at step zero to 0.85% at step 240 and 0.26% at step 2,522. Remaining development F1 was 0.63%. Training loss improved without evidence of better generated answers. The answer-generation recipe at this scale failed even for the matched attention control. This is not evidence that no amount of training could work, and it does not diagnose a COG-specific binding failure.

The final attention snapshot (including optimizer) SHA-256 was `4dc5ef80c72803e40f1a527ab7fdf4ecf16c21ede4c3c0b3112ef73a777859f6`. Receipt ZIP SHA-256: `30f46f9f54d2794da24c20423f399f0399118f24107054f23110f254776fa2eb`. The missing native COG cache, missing later receipts and absent session log preclude scoring COG at 3,840 or 10,088 questions. Earlier COG progress at step 480 is not an evaluation. Do not treat the final attention receipt as a head-to-head comparison and do not silently rerun the same recipe.

## Next development decision

Pause the answer-only recipe. Start from stronger matched general-language training and use native next-token generation throughout. Require the attention control to demonstrate reliable near-context answering first. A matched evidence-revision and distance test becomes informative only after both models clear that bar. Save paired per-case receipts outside the GPU session at each milestone rather than relying on the notebook's cache alone.

[Earlier paired milestone](CURVE-240.md) · [Locked protocol](CURVE-PROTOCOL.md).
