# One-record candidate admission

The previous review required multiple informal handoffs. The candidate is now bound to one exact review record (review_template.json). All evidence fields remain pending. An authorized independent reviewer must supply the actual source-rights/privacy, deduplication, withheld-panel contamination, custody and review-authority evidence and explicitly approve the CodeParrot substitution. This is not a request to review or access protected official TEST. The raw candidate and approval belong in private storage. The review JSON format check cannot authenticate a reviewer's identity; use the established Veritas independent review process or an authorized reviewer. No self-approval, no automatic promotion.

After approval in the private workspace, run:
`python promote_candidate.py --candidate-recipe recipe_codeparrot_candidate.json --candidate-pack PRIVATE_CANDIDATE_PACK --expected evidence/corpus-replay-003.json --review PRIVATE_APPROVAL.json --out PRIVATE_ADMITTED_RELEASE`

The promotion verifies original pack and panel identities and copies every data file and all six schedules byte-for-byte; only review/recipe metadata changes. The trainer and evaluator now require this approved data binding. Campaign compute approval and per-run receipts remain separate. The trainer will not accept the original proposed recipe or unadmitted candidate. If data corrections are needed, preregister and reconstruct a new candidate, do not mark a changed corpus as the original.
