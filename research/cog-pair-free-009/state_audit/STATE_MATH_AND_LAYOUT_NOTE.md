# COG009: recurrent retention and redundant state padding

Both implementation findings are supported, with one numerical qualification: the real-arithmetic gate is strictly below 0.99 for finite logits, but FP32 can round a saturated gate slightly above 0.99. Neither finding establishes improved agent memory or explains the completed 006 failure by itself.

## Direct recurrent-state retention

The width 64 controller computes a candidate and gate logit from its current normalized layer input. Before pairing, its gate is

\[
\widetilde g_{t,i}=0.5+0.49\,\sigma(a_{t,i}).
\]

Adjacent gate pairs are averaged and then duplicated:

\[
g_{t,2j}=g_{t,2j+1}=\tfrac12(\widetilde g_{t,2j}+\widetilde g_{t,2j+1}).
\]

Averaging preserves the range. The `scan` operation applies

\[
r_t=g_t\odot r_{t-1}+(1-g_t)\odot\tanh(z_t).
\]

Holding the candidate inputs and gates fixed, the direct contribution of an earlier recurrent state is

\[
\Delta r_{t+N}=\left(\prod_{i=1}^{N}g_{t+i}\right)\odot\Delta r_t,
\qquad
\|\Delta r_{t+N}\|_\infty\le 0.99^N\|\Delta r_t\|_\infty.
\]

Consequently, in real arithmetic:

- At 4096 steps, the direct retention coefficient is at most **1.323600954×10⁻¹⁸**.
- The supremum of its continuous half-life is **68.96756 steps**; by 69 whole steps, even the slowest permitted fixed gate has halved this direct contribution.

This is a conditional sensitivity bound for the recurrent `r` channel. It is not a bound on the full nonlinear model's Jacobian, the influence of all earlier observations, or task memory. Other paths can encode or refresh information. The direct slots and associative background memory have different update laws; a preserved direct slot is not subject to this gate decay. The bound therefore motivates examining where long-lived goals are stored, but does not prove that the whole controller must forget them after 69 events.

**Floating-point qualification.** CPU FP32 evaluation of the saturated expression gives `0.9900000095367432`, because sigmoid can round to 1 and the constants/arithmetic are rounded. Thus the literal implementation assertion `g < 0.99` is not universally correct. The ideal product of that stored scalar over 4096 steps is **1.323653181×10⁻¹⁸**, with half-life **68.96763** steps. This barely changes the timescale. These scalar powers are not a proof of every rounded accumulation performed by a particular scan kernel. The observed trained-checkpoint gates in the executed fixtures ranged from 0.5056808 to 0.9862956; that sample range is not a universal bound.

## Padding in the returned memory tensor

The expansion factory changes each layer's memory to shape 32×32. Its first eight rows contain direct slots whose meaningful width remains eight; the remaining 24 columns of those eight rows are explicitly zero-padded. The background memory uses the remaining 24×32 block.

| Per-layer component | Meaningful floats | Current allocated logical floats |
|---|---:|---:|
| Recurrent state, 64 | 64 | 64 |
| Direct slots, 8×8 | 64 | 256 |
| Background, 24×32 | 768 | 768 |
| Total | 896 | 1088 |

The redundant padding is **8×24=192 zero floats per layer**. With two layers and FP32, it costs **1536 bytes per stream**. The current logical state is **8704 bytes**; separate `R[64]`, `S[8,8]` and `BG[24,32]` tensors require **7168 bytes**, a **17.647% logical-state reduction**.

The source reads direct slots through `s[:,:8,:8]`, uses `s[:,8:]` for the background, and explicitly pads the returned direct slots before concatenation. It does not read the discarded padding as active memory.

## Executed engineering verification

The actual 006 trained COG checkpoint was verified against SHA-256 `28225f51c38006c03db555a4645c0879106b89a1f5626fef92da94e4a5f0c273`. CPU FP32 checks used batches 1/16 and prefill lengths 1/33/512:

- All six returned-state cases had exactly zero padding in both layers.
- A demonstration pack into separate recurrent/direct/background tensors occupied exactly 7168 bytes per stream, including directly retained backing storage.
- Unpacking restored the original 8704-byte logical layout. All six state hashes matched their round trips exactly.
- Twelve continuation cases—one or 17 further events per state—produced matching logits, carried states and all five head choices. Final state hashes were identical.
- A state with nonzero data in the supposedly unused padding was rejected rather than silently truncated.

The demonstration is in `verify_state_layout.py`; results, fixture seeds, source/input/state hashes and observed gates are in `STATE_LAYOUT_VERIFICATION.json`. No model source, trained weight, optimizer state or task panel was changed. The frozen model still consumes the original layout. Integrating a packed inference state would need a separate interface/kernel change and timing measurements; repeated unpacking would reintroduce temporary allocations.

## Distinct from retaining oversized views

The separate `compact_state.py` copy addresses backing storage retained by views while keeping the original tensor layout and values. For a 512-event prefill, the existing trained controller can retain 40 KiB of backing storage per stream for 8.5 KiB of logical state. Copying those views reduces backing storage to 8.5 KiB, but leaves the 1536 padding bytes intact.

Removing the zero padding is a second, different change: 8.5 KiB logical state to 7 KiB. These reductions must not be counted twice or presented as increased memory capacity, better goal retention, or a measured serving gain. They concern storage representation of the same state.
