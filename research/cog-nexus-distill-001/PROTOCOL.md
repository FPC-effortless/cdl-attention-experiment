# COG-NEXUS-DISTILL-001 protocol

Question: does training-only MiniLM transfer improve relation scoring on the
frozen COG entity proposals? MiniLM previously recovered more cross-sentence
relations even where both models could find both endpoints. This study tests
whether that knowledge is transferable to COG's small endpoint scorer.

Use the verified DWIE fold already used in COG studies: 614 train,
88 development, 100 official benchmark articles. This is a
previously examined benchmark, not independent validation of this
objective. A promotion of the objective requires another untouched
real corpus. Teacher states are computed on the 614 training articles
only. Both models' pair scorers see the **same predicted COG spans**
during training. Reference labels supervise the student and score its
predictions. No evaluator spans, evidence positions, supplied addresses
or teacher are used at inference.

Freeze the three existing local COG checkpoints. Train the same
residual endpoint-only scorer with the same four epochs, candidate-pair
sampling, initialization and optimizer seeds under three arms:

1. **Gold:** gold-label weighted BCE only.
2. **Distill:** add standard independent-label Bernoulli distillation
   from frozen MiniLM seed 107 on the same COG spans, temperature 2,
   loss weight 0.5 after temperature-squared scaling.
3. **Shuffled:** keep the teacher distribution and objective but roll
   teachable logits by one pair inside each training update. This
   breaks correspondence without changing the logits' marginal
   distribution.

Select checkpoints and thresholds by dev F1, then compare micro-F1,
precision and recall for relations whose endpoints do not share a
sentence. A candidate improvement must raise cross-sentence recall
by at least one point and have a positive paired document-bootstrap
95% lower bound versus gold, while losing no more than one F1 point.
Compare transfer versus shuffled to distinguish a semantic signal
from generic score regularization. Same graph and parameters are
guaranteed by reusing the deployed readout; wall time can still vary
with the number of predictions and is not asserted identical.

Code should replay on pinned MiniLM weights and source data. Save
trained student heads and predictions, but not article text,
text-derived teacher activations or upstream model binaries.
