# Fixed-checkpoint candidate readout experiment

This analysis uses 32 fresh action histories chosen before inference, with eight histories per true scope. Each history supplies the same four distinct semantic candidates in each of their 24 possible orders. The trained recurrent state immediately before the action is held fixed. The observed inputs are from a common teacher prefix. Each model sees the visible environment history, including the receipts that resulted from those teacher-selected reads and writes.

Three decision rules are fixed before examining any predictions.

1. The trained positional head chooses its highest-logit position for the offered order. Score its decision across all 24 orders and on the original ordering.
2. A canonical readout sorts the current candidates by semantic value, runs the trained controller once, and maps its choice back to the offered ordering. This costs one model call per decision and some indexing. A model trained on random orders may respond poorly to the sorted convention.
3. An exhaustive readout runs all 24 orders with the same incoming state. Assign each position logit to its semantic candidate, average each candidate's raw logit over all orders, and take the highest mean. Rank exact ties by ascending semantic value and record ties. This measures how much information can be recovered when order-dependent positional biases cancel. It costs 24 action evaluations and is a diagnostic reference.

The primary measurement is semantic scope correctness per history. Report template-level paired changes with the trained model's accuracy averaged over orders. For the two deterministic readouts, report counts correct out of 32 with individual histories retained. Record top-two margins and ties. All four trained recurrent checkpoints use the same histories. The 24 orderings are repeated measurements of a single history. Scoring these alternative readouts tests one scope decision. No model is retrained and no new carried state is used to support a subsequent decision.

The canonical rule can force a stable answer even when the model always selects the same position. Accuracy on balanced true scopes distinguishes that behavior from a correct goal-to-candidate mapping. Neither diagnostic has an assumed positive effect.
