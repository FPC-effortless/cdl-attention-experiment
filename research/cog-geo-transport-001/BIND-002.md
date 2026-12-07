# COG-GEO-BIND-002 — audit response (2026-12-07)

Original model unchanged. The new reference introduces independent joint content-phase moments, top-k forward writing with a dense straight-through gradient, and conditional read normalization. No token-history self-attention; bounded slot attention remains.

Joint recurrence: J'=(1-w) exp(i theta) J + w L v. It separates the supplied two-write collision at full rank with one nondegenerate frequency. It does not prove exact age retrieval, general injectivity or learned binding. Rank compression and finite frequencies lose information. Sparse writes prevent off-support forward changes but do not establish correct routing or hardware acceleration. The gradient is biased; the reference still computes dense scans. Conditional normalization changes attenuation, not routing. Phase-path physical pruning remains outstanding.

Executed PyTorch 2.10 CPU engineering evidence:
- Identical original payload; joint difference norm 0.20652026292365325; latest value recovered for both cases using known two-write schedule.
- Six configurations passed causal logits, streaming, final state and finite gradients, including active joint outputs.
- Exact top-2 forward support and finite surrogate gradients.
- Default rank 0 / 4 / 8 / 32: parameters 360002 / 361282 / 362562 / 368194; state bytes 12544 / 20736 / 28928 / 78080.
- Zero optimizer updates; CUDA unavailable; no quality or speed claims.

Reproduce: python test_binding.py. Verified Git blobs match executed local sources: model.py 2d33cf162b972d6581c2237cbfcf58b922acff72; binding.py e56d289a90dbabb2a1197cc09b0066fc4354318d; test_binding.py 7244897ac7c9536bb14fd0735fcaed29b5f031f6. Complete private archive: SHA256 7b222fe9d04920b2d8718f6fe3ccbfd5ccdd4336d9d2fd16d8ed79a65455f4d2. Saved to user's Library and Google Drive.

Next: CUDA preflight, matched state-capacity nonrotating controls, rank / sparse / normalization factorial, GSA / Gated DeltaNet / native COG / GRU / optimized RoPE GQA controls. Use real raw documents, common tokenizer, protected test splits, three paired seeds, independent equal-exposure/FLOP/wall-time curves and actual memory/latency. Evaluate source-grounded temporal selection and correction/preservation after matched posttraining. No supplied addresses/roles/timestamps or answer routes. Calibrate data budgets and convergence before full training. No promotion or main merge. The full archive contains the detailed prospective protocol.
