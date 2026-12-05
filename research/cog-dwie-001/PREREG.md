# COG-DWIE-001: external architectural qualification

This protocol is set before running or inspecting DWIE model predictions.
It tests whether RELATION-002's endpoint scorer is the better default
on news articles from a different corpus and label schema, not zero-shot
transfer. Keep Wikipedia study results separate.

## Corpus and eligibility

- Use [official DWIE](https://github.com/klimzaporojets/DWIE/tree/575e0be3e6f980b77152f587b26530082f94a6c1) English articles; certify each source text against the authors' content hash and character-offset alignment.
- Use all 100 official test IDs. If verified text is missing, pause official test claims and record missing IDs; do not substitute convenience articles. Require at least 98% of the original 702 train IDs before fitting. Keep the test split unchanged and untouched for model selection.
- Sort verified official train IDs by SHA-256 of the ID string; use the first 88 for development and train on the rest. Deduplicate exact text across folds before training. Freeze the source/test audit, architecture, fit seeds (107, 113, 127) and threshold scans before scoring test.
- Tokenize documents from characters only; use a fixed Unicode word/punctuation tokenizer and fixed paragraph/punctuation sentence segmentation. Align annotation offsets afterward. Train six coarse entity types from fixed concept-to-type mapping. Keep every annotated relation with valid endpoints in the scoring denominator, even when its mentions cannot align to tokens. Log span coverage and rare or train-unseen relations; do not exclude such test triples.

## Comparisons

1. Run matched local and full attention models with same type mapping,
   training documents, optimization, dimensions and dev threshold grid.
   Neither gets entity or evidence labels at inference.
2. Freeze trained local entity proposals; compare the original scorer,
   endpoint-only residual, two nearby sentences and two distant sentences.
   Match initialization, steps and dimensions among residual arms.
3. If a reproducible pretrained joint extractor is available for these
   fully raw-document conditions, run it separately and distinguish any
   corpus exposure. Do not claim competitive cross-model quality
   without a practical reference.

## Decisions

- Primary metrics: directed relation micro-F1 and recall on relations
  whose endpoint mentions never share a sentence. Bootstrap documents
  paired across arms, average corresponding seeds before the contrast.
- Secondary: precision/recall curve, recall at a dev-selected
  high-precision operating point, proposal ceilings, deterministic
  bytes read/structured buffers when available and real end-to-end
  CPU timings (batch one; report p50 and p95 with entity-pair fanout).
- Keep endpoint-only by default unless nearby evidence improves
  cross-sentence recall by at least 1 point with positive paired 95%
  lower bound, loses no more than 1 F1 point, and adds at most 15% median
  full-request time in the largest document band. Otherwise report
  the failed gate and leave evidence optional. Persistent memory
  remains disabled; a relation extractor does not establish factual
  write correctness or reliable revision.
