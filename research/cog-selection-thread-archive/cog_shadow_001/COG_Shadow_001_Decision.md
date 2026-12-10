# COG-SHADOW-001: adopted experiment-selection decision

Date: 10 December 2026 (Africa/Lagos).

Status: operating policy adopted; campaign binding pending. This records the user's decision following COG-SELECTION-002. It does not start training, change an active campaign or authorize external publication.

## Current operating rule

Ridge determines experiment priority. It has no authority to cancel a candidate, reduce a candidate's training allocation or terminate a fit. The next adequately budgeted COG comparison is to evaluate the selector in shadow mode: lock the hypothetical picks, complete every declared arm and seed, then adjudicate the choices.

The primary question is whether the locked shortlist would exclude any configuration that satisfies both the campaign's language and memory requirements. The language and memory bars must be specified together before fresh outcomes are observed. Previously proposed selector noninferiority margins are not automatically adopted as the model's qualification thresholds.

## Decision and data boundaries

1. Freeze the static ridge coefficients, feature schema, scaler, source evidence and candidate manifest. Lock its primary top-two picks before any prospective candidate training begins. A complete ranking can determine execution priority, but every candidate retains its full budget.
2. Freeze a uniform random top-two control without replacement from the same eligible candidate pool. Commit its random seed before outcomes. Exact random enumeration may additionally describe the expected control result during adjudication.
3. Treat prefix-loss or other continuation policies, if included, as separately named secondary shadow policies. They are not the original static ridge policy and may see only information available at their declared decision rung.
4. Store choices in a decision record with policy/input hashes and a timestamp, and retain the committed digest outside the mutable decision payload. Reveal later outcomes only to the adjudicator after commitment. This document and template do not implement or attest an external timestamp service or training-runner integration.
5. Keep official TEST and reserved worlds excluded from fitting, ordering, stopping, threshold selection and shadow-policy tuning. Use the campaign's approved qualification-development data. Final protected evaluation remains governed by its independent protocol.

## Complete every arm and preserve informative failures

Reserve the full training allocation for every declared arm and seed, plus evaluation, persistence, retries and other recorded overhead. Adequacy must be justified by the campaign's data exposure, memory-task exposure, learning-rate schedule and learning-curve evidence; a short completed screening run is insufficient.

Selector-driven stopping is prohibited. Numerical or infrastructure failures are recorded under the campaign's separately frozen failure/recovery policy. A missing or failed endpoint makes the full comparison incomplete; it is not a zero-valued competence label or evidence that an exclusion was correct.

After all required endpoints are available, report joint-qualified configuration count, which qualified configurations each shortlist would exclude, whether at least one qualified candidate remains, and language and memory outcomes separately. A zero qualified count makes competent-model retention/elimination rates null and uninformative. It does not constitute a safe-elimination success.

## Financial interpretation

The historical 45% is a nominal training-only counterfactual from a separate short continuation pilot. It earns zero credit in the next campaign's budget. Plan for 100% of all declared full endpoints and complete overhead.

A successful shadow comparison can establish whether early choices preserve joint quality in that campaign. Every arm still completes, so shadow success does not establish realized training savings. Automatic pruning remains disabled and budget credit remains zero after shadow completion unless a separate, justified live comparison establishes actual complete-cost benefit and the operating policy is explicitly revised.

## Campaign bindings still required

- Candidate configurations, mechanism inventory and seed list.
- Source, recipe and data-role manifests with hashes.
- Full per-arm budgets and adequate-training rationale, including real-text and memory-task exposure.
- Language and memory gate specification, baseline identities and seed aggregation rule.
- Selector fitting-data manifest and frozen coefficient/scaler hashes, including an explicit scope assessment for changed mechanisms or scales.
- Random-control seed commitment, decision record format and endpoint-reveal procedure.
- Complete resource ledger and failure/recovery policy.

No specific next campaign has been bound or modified by this decision record. The accompanying JSON is a configuration template, not an executable training job.

## Evidence continuity

The COG-SELECTION-002 implementation, archived measurements and original report remain unchanged. The current prospective protocol has an adopted-policy notice distinguishing this shadow-only operating decision from its retained future live-comparison proposals.

Prior study: https://github.com/FPC-effortless/cdl-attention-experiment/blob/58161d3d9fdbfabe6c8a61a1e0e831fff8a80ce0/research/cog-surrogate-001/REPORT.md
