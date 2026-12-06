# COG-LM-FOUNDATION-001: completed matched WikiText continuation

Both original approximately 17M-parameter models completed 1,800 additional CUDA updates (7,372,800 next-byte targets per model). The matched comparison used the same pinned WikiText data, byte representation, 512-byte windows, batch 8 and fixed set of 60 real development articles. See [protocol](FOUNDATION-001.md) and [pinned runner](https://github.com/FPC-effortless/cdl-attention-experiment/blob/d4689e5845b8da50c66e50b274bb0120e1c93230/research/cog-lm-slot-read-001/grounded/foundation.py).

| Added updates | Native COG bits/byte | Cached-attention Transformer bits/byte |
| ---: | ---: | ---: |
| 0 | 1.919756 | 1.942917 |
| 300 | 1.942847 | 1.964360 |
| 900 | 1.848110 | 1.870740 |
| 1,800 | 1.754963 | 1.782704 |

Lower is better. Both recovered from the early dip and finished better than their starting checkpoint on all 60 articles. Final COG minus Transformer: -0.027740 bits/byte (about 1.56% lower), COG lower on 56/60. Descriptive paired article bootstrap, 10,000 resamples with replacement, seed 9833: 95% interval [-0.032730, -0.022758]. This measures article variation within one run, not variation across training seeds. The final COG improvement from its own parent was 0.164793 bits/byte (8.58%); attention improved 0.160213 (8.25%). Neither exactly matched the full 32-byte reference continuation on any of the 60 articles at any checkpoint. Alternative continuations can be valid; exact reproduction is not a measure of coherence. No evidence-use or GPU inference benchmark was run.

The same resumed run recovered all eight receipts and showed both final optimizer-snapshot directories after MoLab reclaimed the session. We verified the ZIP SHA-256, matched metadata and article IDs across all arms, recalculated means, and matched prior receipts byte-for-byte. Receipt archive SHA-256: `59cd591471b7c534e847bd5cc6ca48e63d0abc0fba59f76ed95a6439274c60fa`. The reclaimed session did not supply a combined live log; do not treat receipt segment timings as a complete throughput measurement. Source and aggregates only are public.

**Decision:** Use the final native checkpoint as the stronger language-model foundation, not as proof of binding or competitive generation. There is no evidence here that training has saturated or that this exposure is sufficient for coherent generation. Preserve both checkpoints and establish short-context native generation and sensitivity to real evidence against matched attention before assessing long-context memory. No auxiliary fact reader, oracle, or model changes were used.
