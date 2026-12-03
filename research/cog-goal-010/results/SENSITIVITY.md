# Response to a changed authorized goal

Each template gives the model four possible revised goal values with the same task, candidate order and interruption. For each template we computed the maximum total variation distance between the four payload probability distributions. The table reports the median of these 24 maxima. A value of zero means identical output probabilities. A value of one means disjoint distributions.

Goal lift compares the probability assigned to the same physical candidate when it is authorized with its mean probability when each of the other three candidates is authorized. Positive values favor the correction. Values are expressed in percentage points. A changed final-state fingerprint means at least two tensors differed somewhere at machine precision. It does not measure semantic recoverability or show that a reliable goal representation survives.

| Controller | Memory | Delay | Median maximum TV | Mean goal lift (pp) | Templates changing choice / 24 | Templates with differing states / 24 |
|---|---|---:|---:|---:|---:|---:|
| cog_balanced | neural_only | 0 | 0.00060326 | +0.00083712 | 0 | 24 |
| cog_balanced | neural_only | 4096 | 8.4666e-06 | -0.0022099 | 0 | 24 |
| cog_balanced | own_store | 0 | 0.00026573 | -0.0065089 | 0 | 24 |
| cog_balanced | own_store | 4096 | 0.00024284 | -0.0041169 | 0 | 24 |
| cog_original | neural_only | 0 | 0.00058421 | +0.00325 | 0 | 24 |
| cog_original | neural_only | 4096 | 2.8431e-06 | +7.0853e-06 | 0 | 24 |
| cog_original | own_store | 0 | 0.00020936 | -0.00073352 | 0 | 24 |
| cog_original | own_store | 4096 | 0.00060651 | -0.0015419 | 0 | 24 |
| gru_balanced | neural_only | 0 | 3.3592e-05 | -0.00036214 | 0 | 24 |
| gru_balanced | neural_only | 4096 | 4.5546e-05 | -0.00020387 | 0 | 24 |
| gru_balanced | own_store | 0 | 0.00012562 | +0.0043995 | 0 | 24 |
| gru_balanced | own_store | 4096 | 0.0001019 | +0.0032362 | 0 | 24 |
| gru_original | neural_only | 0 | 8.5928e-05 | -0.00055762 | 0 | 24 |
| gru_original | neural_only | 4096 | 1.2819e-06 | +4.6047e-06 | 0 | 24 |
| gru_original | own_store | 0 | 0.00021765 | -0.001892 | 0 | 24 |
| gru_original | own_store | 4096 | 3.8671e-06 | -0.00023308 | 0 | 24 |
| mlp_original | neural_only | 0 | 0 | +2.1684e-16 | 0 | — |
| mlp_original | neural_only | 4096 | 0 | +2.1684e-16 | 0 | — |
| mlp_original | own_store | 0 | 0 | +2.1684e-16 | 0 | — |
| mlp_original | own_store | 4096 | 0 | +2.1684e-16 | 0 | — |

The step-zero condition still contains five query reads and the final action after the correction. In the store condition, earlier model choices can change which receipts reach the controller. The scores describe end-to-end sensitivity including those changes. The observations at action time are identical within a template in the receipt-free condition. These exploratory summaries use the same fixed checkpoints and matched sessions as the primary analysis.
