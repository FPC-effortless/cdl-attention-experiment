# Adaptive final-read supplement

Declared after inspecting the completed seed-9001 primary panel (U: zero complete pairs under all original interventions; U_ctx: one with write+query correction). This is explicitly adaptive exploratory analysis, not preregistered confirmation.

Same first-four episode panel and all six COG checkpoints. Process history using original 128-byte chunks, then query except its final token; insert a codebook payload in the true target protected row immediately before final-token inference. Obtain the payload from the last annotated record for that target identity, transformed through each layer's learned payload_map(one_hot(code)). Force final read role and target address. This bypasses prior record encoding, retention and intermediate query writes, but does not guarantee that the injected codebook state is on the learned manifold.

Controls: native final-token replay with discrepancy recording; query-role/address correction without payload replacement; correct payload in an irrelevant slot; wrong payload in the correct slot (rotate digit code, flip permission bit); gold payload with natural read routing. Use original unrestricted vocabulary outputs and recipient-target correctness. These results are privileged interventions, never learned model performance or deployable inference.
