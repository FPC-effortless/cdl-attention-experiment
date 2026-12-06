# COG-LM-FOUNDATION-001 at 300 extra updates

Both models processed 1,228,800 additional byte targets on the same deterministic WikiText draws, beginning from verified original archived weights. The model and ordinary next-byte objective were not changed. This is the first paired checkpoint, not qualification.

| Model | Start, dev bits/byte | +300 updates | Paired change, 95% article bootstrap interval |
|---|---:|---:|---:|
| Native COG | 1.91976 | 1.94285 | +0.02309 [0.01547, 0.03045] |
| Cached attention | 1.94292 | 1.96436 | +0.02144 [0.01284, 0.03001] |

Lower is better. This is deterioration on the fixed 60-article development panel in 50/60 COG cases and 44/60 attention cases. Both had 0/60 exact 32-byte continuations; the mean matching prefix went from 2.03 to 1.95 bytes for COG, and 2.17 to 1.90 bytes for attention. The exact continuation is a stringent single-reference diagnostic, not a human coherence rating. The shared deterioration at this point is not an architecture-specific memory finding. The later fixed milestones can distinguish an early regression from an unproductive continuation regimen. The article bootstrap does not capture seed or recipe variation.

GPU replacement: MoLab reclaimed the runtime. All four milestone receipts survived independently and were downloaded with SHA-256 `c3590a465ec103e52c3198e76d0350956940a39d2be9218c2cd2b09f191f0bd8`. Verified recoverable optimizer snapshots: native COG at 720 and attention at 300. The pinned launch resumed from those states; COG step 720 is progress, not a paired evaluation.

[Protocol](FOUNDATION-001.md)
