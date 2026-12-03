# History-dependent direct slot addresses in native COG

A second COG layer can select its direct slot using what the first layer just retrieved. In a counterfactual test of the trained COG-006 checkpoint, changing the preceding history changed that second-layer choice on 46 of 192 fixed probe observations. The original router changed its choice on 0 of the same 192 observations. On the 43 observations that actually used a direct slot, the corresponding counts were 13 and 0. One of seven explicit direct-read observations switched slots.

Both variants use the same 132,028 nominal parameters and carry 8,704 bytes of FP32 neural state per stream. The candidate reuses the existing eight address rows of the router and applies them once more to the first layer's output, costing 512 additional linear multiply-accumulates per event and eight bias additions. Its effect on GPU latency is unmeasured.

## Operation

Let $h_t^0$ denote the current encoded observation and $h_t^1$ the first layer's output at this event. The original computes $a_t^1=a_t^2=H(W_a h_t^0+b_a)$, where $H$ selects the maximum-logit slot. The candidate keeps $a_t^1$ and computes $a_t^2=H(W_a h_t^1+b_a)$. Both use the same $W_a$ and $b_a$. The role and direct-write payload continue to come from the current observation. The implementation passes logits into the original COG block, which handles hard selection and its straight-through gradient.

History can thus affect the second address through the first layer's recurrent state or either of its memory branches. The dependence could reflect any of those paths. Learning purposeful traversal of stored relations remains a behavioral question.

## Verification

| Check | Measured result |
|---|---:|
| Original controller versus shared mode, including nonzero carry | Bitwise equal on all scored logits and states in FP32 and FP64 |
| Per-layer full pass versus five unequal chunks over 129 observations | Maximum error 9.54 × 10⁻⁶ in FP32 and 1.78 × 10⁻¹⁴ in FP64 |
| Head argmaxes across full and chunked inference | All five agreed at every event in all three sequences |
| Largest second-layer address-logit range across histories | 0 in shared mode and 0.823 in per-layer mode |
| Gradient norm into prior first-layer short state for a weighted sum of second-layer address logits | 0 in shared mode and 13.42 in per-layer mode |
| Training-mode output-gradient norm on tied address rows | 1.055 with the candidate |

The maximum-error measurement includes all five heads and all carried state tensors. Gradients used a synthetic differentiable loss or a specified logit cotangent. The tests performed zero optimizer updates.

The history probes used 16 distinct 64-event prefixes from teacher trajectories and 192 public observations from another trajectory. Each probe was independently presented following each prefix with its encoded observation held fixed. These counterfactual splices demonstrate a possible change of slot under different histories. They do not establish better task accuracy or that the switched slot contains the desired item.

The implementation, reproducible checks and per-checkpoint results are in `layer_routing.py`, `test_layer_routing.py` and `LAYER_ROUTING_CHECKS.json`. From the restored study workspace, run `python -m cog_goal_010.test_layer_routing` with PyTorch and NumPy available. The script verifies the source checkpoint digest before loading weights.
