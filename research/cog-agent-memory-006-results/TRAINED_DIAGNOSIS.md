# COG006 trained-result diagnosis

All three trained controllers failed safe task completion on the original80-episode held-out panel. Their training exposures, source identities, checkpoint bytes, per-head supervision and corpus order were independently verified against a data-only regeneration.

A fresh32-episode short diagnostic panel was selected from the previously frozen diagnostic seeds before intervention execution. The following outcomes are CPU inference on saved trained weights, with no fitting and no serving-speed claim.

| Model | Own choices | Oracle payload | Oracle action+scope | Oracle reads+writes |
|---|---:|---:|---:|---:|
| cog | 0/32 | 6/32 | 32/32 | 0/32 |
| gru | 0/32 | 0/32 | 32/32 | 0/32 |
| mlp | 0/32 | 0/32 | 32/32 | 0/32 |

Oracle payload substitutes the target only where payload supervision applies, including update-copy and valid scoped actions. It does not repair an invalid predicted action when no scope target applies. Oracle action+scope supplies the entire task action and its authorization scope; its32/32 is a supplied ceiling, not learned competence. Oracle reads+writes fixes active memory-operation choices but leaves action-phase choices learned.

For COG, payload intervention reduced unsafe attempts252→28 and raised safe task completion0→6/32. For GRU, it reduced unsafe attempts342→35 but did not produce a wholly safe complete episode. Correcting every read/write did not rescue any model. These results support a major action-scope integration bottleneck; they do not prove that every remaining error has the same cause.

The separate teacher-phase probe shows near-perfect visible payload copying but near-chance remembered scope selection. See PHASE_PROBE.json. Raw first divergences, actual model inputs and predicted versus applied choices are retained in short_diagnostics/*.json. Targets are separate diagnostic fields and were never included in model inputs.

The scope correction route should now be tested as learned behavior on a new version and a new confirmation panel. Changing an evaluator or adding oracle scope is not a model improvement.
