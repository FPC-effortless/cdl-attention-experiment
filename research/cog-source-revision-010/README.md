# Can a frozen model revise one fact, retain another, and reject a rumor?

This extends the frozen-branch experiment with paired sources and genuine revisions. All 27 checkpoint files were hash-checked against the preceding measurements. Their prior suffix training used a blank, an unrelated official record, or a rumor. The paired same-person authoritative revision versus rumor test is a transfer test, not evidence about convergence under direct revision training.

For each seed we reuse the 64 held two-record configurations. Cross the two histories, two choices of updated subject and two new digits absent from the prefix to give 512 episodes per model. In each episode ask for both people on a blank branch and after either “Log: Ada:3. ” or “Fib: Ada:3. ” (illustrative name and digit). The official record overrides only the stated person's old value; the rumor changes neither value. The new value is unique, so guessing the other original value cannot solve a correction. Questions are ordinary bytes, and scoring uses unrestricted vocabulary argmax. Both conditional and unconditional strict counts are reported. Shared configurations across models and repeated episode branches are not independent replicates.

COG write-scale interventions multiply only the observed first-layer continuous background **change** at the suffix digit by 0, 0.5 or 1. The remainder of the state at that byte is natural and future positions run normally. These interventions are diagnostics; the native pass uses weight 1. In both source branches the intervention uses the same multiplier. Baselines receive the identical native episode set.

## First-layer geometry

At the digit, the continuous bank update has the form B' = B + g k (v − kᵀ B)ᵀ with unit key k, value v and effective gate g, including the background-role decision. Every COG run independently reconstructed the actual delta with a maximum absolute error below 1.2e-7. In the native first layer the projections for k, v and g see local features derived from the last five bytes. Those bytes are identical for Log and Fib at the matched digit. Their measured projections and gate agree exactly. Earlier bytes can change B and thus the update residual; the complete write need not be identical. The full model also has other paths for source information.

keys.py separately crosses all four names and four digits with both markers and isolates key similarities under changing only the name or digit. In the episode geometry, the initial keys are measured at the two original digit positions in the longer prefix template. Read overlap is the maximum absolute dot product with a background-active first-layer query over the question; it is a descriptive statistic and not an intervention on read alignment.

## Findings

Blank-trained COG seed 9743 began with both original facts correct on 428/512 episodes. Native official correction and unrelated retention succeeded jointly in 400 of those 428. Both rumor answers were correct in 10/428, and no episode satisfied both source branches. At half-strength the corresponding counts were 85, 339 and 1; at zero strength they were 0, 428 and 0. Native output on either question differed between the two sources on only one of all 512 episodes. The mean native digit-time effective gate was about 0.899. The revised-digit key was more similar on average to the intended original key (cosine 0.559) than to the bystander's original key (0.046). The addresses therefore show some selectivity in this seed even when source-dependent updating fails.

Across nine native COG checkpoints, there were 10 unconditional strict successes in 4,608 model–episode evaluations; GQA had 6 and GRU 1. This is a descriptive count under this fixed training regime and test. Role blindness at the local COG write site is architectural for these matched inputs. The very low strict scores across all architectures leave insufficient revision training as a common explanation. No architectural replacement or new training procedure is qualified here.

## Reproduction

Use the research branch's sibling modules, NumPy, CPU PyTorch, and the hash-matching weight files from experiment 009 (recover.py can reconstruct them). The evidence archive includes raw two-question predictions on each source/intervention and per-checkpoint geometry summaries. After extracting the raw results:

```bash
python measure.py C 9743 delay /path/to/weights/C-9743-delay.pt /path/to/009/results/C-9743-delay.json results/C-9743-delay.json
python keys.py /path/to/weights keys.json
python verify.py .
python report.py .
```
