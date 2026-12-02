# COG pair-free recurrence: exact implementations and measured trade-offs

**Result:** the native COG delta recurrence can be computed without token-pair score matrices, with unchanged outputs, gradients, state dimensions and learned parameters. The two straightforward implementations tested here are substantially slower than the existing chunked implementation on this CPU fixture. The parallel affine version also retains substantially more autograd storage. Removing token-pair products alone is therefore not an efficiency improvement.

These are executed arithmetic and implementation experiments. There was no model fit, no GPU measurement and no task-capability evaluation in this study. The frozen COG006 experiment was not modified.

## Exact per-event computation

Let \(k_t,q_t\in\mathbb R^K\), \(v_t\in\mathbb R^V\), \(\beta_t\in\mathbb R\), and \(M_t\in\mathbb R^{K\times V}\). Native COG's update and its post-write read are

\[
e_t=v_t-M_{t-1}^{\mathsf T}k_t,
\qquad
M_t=M_{t-1}+\beta_t k_te_t^{\mathsf T},
\qquad
y_t=M_t^{\mathsf T}q_t.
\]

Each event computes its own key, query, value and write strength upstream. The direct recurrence compares the current key/query with the fixed-size state. It never forms similarities between the current event and an array of past events. The direct implementation is `serial_delta` in `pair_free_delta.py`.

To see why this equals the existing chunked implementation, let a chunk begin at state \(M_0\), and write its update residuals as \(u_t=\beta_te_t\). Since

\[
M_{t-1}=M_0+\sum_{i<t}k_iu_i^{\mathsf T},
\]

the residual equation is

\[
u_t+\beta_t\sum_{i<t}(k_t^{\mathsf T}k_i)u_i
=\beta_t(v_t-M_0^{\mathsf T}k_t).
\]

The existing triangular solve computes these same \(u_t\), then reconstructs the inclusive read using \(i\le t\). Its token-pair products are a parallel implementation device, not an additional attention module. Replacing them with the serial recurrence changes computation order, not the model's mathematical memory capacity or task ability.

## Pair-free parallel formulation

Define feature-space affine maps

\[
A_t=I-\beta_tk_tk_t^{\mathsf T},
\qquad B_t=\beta_tk_tv_t^{\mathsf T},
\qquad M_t=A_tM_{t-1}+B_t.
\]

Chronological composition is associative:

\[
(A_2,B_2)\circ(A_1,B_1)
=(A_2A_1,\ B_2+A_2B_1).
\]

`affine_prefix_delta` implements an inclusive Hillis–Steele scan of these maps within causal chunks. Its matrices are over memory features \([K,K]\), not pairs of event positions. However, products of the rank-one updates become dense; the scan does not retain the cheap rank-one arithmetic of a single update.

| Implementation | Forward work | Carried state | Additional qualification |
|---|---|---|---|
| Original chunked delta | \(O(BT[KV+C(K+V)])\) | \(O(BKV)\) | Local \(C\times C\) event-pair products |
| Direct recurrence | \(O(BTKV)\) | \(O(BKV)\) | \(T\) dependent updates; current implementation uses a Python loop |
| Dense affine scan | \(O(BT\log C(K^3+K^2V)+BTK^2V)\) | \(O(BKV)\) | More arithmetic; chunk scheduling remains sequential |

Here \(B\) is batch size, \(T\) events, \(K\) key width, \(V\) value width and \(C\) chunk length. No-gradient affine workspace is \(O(BC(K^2+KV))\), excluding returned outputs. Returning every output itself costs \(O(BTV)\). Generic autograd retains intermediates across the sequence; bounded recurrent state does not imply bounded training memory. The affine implementation can retain \(O(BT\log C(K^2+KV))\) intermediate tensors.

## Executed verification

The original source was loaded only after checking SHA-256 `eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8`.

Twenty-one float64 comparisons covered lengths 1, 17, 31, 32, 33, 67 and 128; two affine chunk sizes; zero/scaled/normalized keys; gates at zero and one; and nonzero initial memory. Gradients were compared independently for keys, values, queries, gates and initial memory.

| Check | Maximum absolute difference |
|---|---:|
| Outputs | 3.33e-15 |
| Final state | 4.88e-15 |
| All five input gradients | 4.26e-14 |

Both new functions also support empty time input, which the legacy helper does not handle. These numerical differences are consistent with floating-point operation-order differences; the algebraic recurrence is identical.

## Measured CPU result

Fixture: batch 2, 128 events, key width 24, value width 32, float32, one CPU thread, AMD EPYC 9V74, PyTorch 2.15.0+cpu. Three warmups and fifteen measured forwards per method. The recurrent state contains 6,144 **logical** bytes across the two streams; returned outputs occupy 32,768 bytes. The affine implementation returns a view into its final 32-state chunk and therefore retains 196,608 bytes of state backing storage after prefill. The original and serial implementations retain 6,144 bytes. The old `persistent_state_bytes` field in the frozen CPU receipt means logical bytes only; `STATE_STORAGE_CORRECTION.json` records the independently checked physical backing sizes. The GPU runner reports both explicitly.

| Method | Median forward time | Relative to original | Unique backing storage of tensors saved for autograd |
|---|---:|---:|---:|
| Original chunk32 | 0.240585 ms | 1.00× | 238,592 B |
| Pair-free direct recurrence | 2.626747 ms | 10.92× slower | 908,288 B |
| Pair-free affine chunk32 | 2.652125 ms | 11.02× slower | 12,598,272 B |

The storage column measures the forward graph's retained tensor storage, not peak RAM or full training memory. It excludes other allocations and outputs. The affine result is about 52.80× the original's retained storage in this fixture. Raw timings and tensor counts are in `RESULTS.json`.

This falsifies the claim that these transparent pair-free implementations are already more efficient. It does not rule out a fused serial GPU kernel, a better affine algorithm, checkpointing/recomputation, or a structurally sparse recurrence. None of those unimplemented alternatives receives credit from this result. CPU timings must not be presented as GPU or production-serving results.

## Sparse indexed specialization

If \(k_t=e_{a_t}\) is exactly one-hot, the same rule reduces to

\[
M_t[a_t]=(1-\beta_t)M_{t-1}[a_t]+\beta_tv_t,
\qquad
M_t[j]=M_{t-1}[j]\quad(j\ne a_t).
\]

If \(q_t=e_{r_t}\), the read is the direct row gather \(y_t=M_t[r_t]\). A write and one read require \(O(BV)\) payload arithmetic once routes are supplied, without scanning or cloning the full table. Sparse writes do not imply sparse reads unless query support is also bounded.

This specialization matched the existing COG004 indexed scan within 4.44e-16 over 97 events and passed 194 bitwise checks that off-address rows were unchanged. The included `indexed_decode_` is an inference-only gather/scatter implementation.

**Forcing previously dense keys to one-hot keys is an architectural change, not an equivalent rewrite of dense-key COG.** Different facts that receive the same learned address can still overwrite or mix. These tests supply integer routes; they establish neither learned semantic binding nor collision-free retrieval. The exact-tag record backend in COG005/006 has additional ownership/version semantics that this numeric row operator does not provide.

## Bounded dimensions do not guarantee bounded values

For a unit key and \(0\le\beta_t\le1\), the homogeneous update \(A_t\) has eigenvalue \(1-\beta_t\) along the key and 1 on its orthogonal complement. Thus \(\lVert A_t\rVert_2\le1\), but it is not a strict contraction in all directions.

Bounded forcing can still accumulate. With \(K=2,V=1\), set \(v_t=1\), \(\beta_t=1/2\), and choose each unit key perpendicular to the current state vector \(m_{t-1}\). Then

\[
m_t=m_{t-1}+\tfrac12 k_t,
\qquad
\lVert m_t\rVert^2=\lVert m_{t-1}\rVert^2+\tfrac14.
\]

Starting from zero gives \(\lVert m_T\rVert=\sqrt T/2\). The executed 1,024-event counterexample produced norm 16.000000000000004 with bounded inputs. This is an operator property, not a claim that the trained COG006 model exhibits this trajectory.

By contrast, a one-hot row update with \(\beta\in[0,1]\) stays within the convex hull of its initial row and the bounded values routed to that row. This is a useful stability property, but it does not solve aliasing or establish sufficient expressivity.

## Reproduction and next decision

From the workspace root containing the audited reference and COG004:

```bash
python cog_pair_free_007/check_and_measure.py
```

`COG007_REFERENCE` can locate the exact hash-checked legacy source. No optimizer updates occur. The saved results are frozen; rerunning timings under different load creates a new measurement and should preserve the old receipt.

The efficient candidate to investigate is sparse bounded routing with explicit aliasing tests, rather than claiming a dense affine scan solves the problem. Any replacement must be compared on learned task success and actual GPU prefill, decode and training cost. The exact serial rewrite is useful as a correctness reference and a possible fused-kernel target; it is not a demonstrated architectural improvement.
