# Compute-accounting reference — prospective only

Public baseline source inspection (2026-12-06; upstream branch links, not final source pins):
- NanoGPT: https://github.com/karpathy/nanoGPT/blob/master/model.py ; estimate_mfu uses 6N+12L H Q T per token, with model-specific parameter count and A100 peak constant.
- NanoChat: https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py ; estimate_flops counts Linear matrix weights and adds layer-dependent attention-window costs. It has value embeddings/gates and untied output weights.
- MiniMind: https://github.com/jingyaogong/minimind/blob/master/model/model_minimind.py ; GQA projections require accounting for query and key/value widths separately.
These estimators are not interchangeable and are not actual device measurements. Exact commits, dimensions, and native COG candidate are not yet frozen. Do not import private source into this public branch.

## Analytic operator conventions
One multiply-accumulate = 2 FLOPs. A dense trainable linear weight matrix of shape [out,in] applied to M positions costs 2 M in out forward, 4 M in out backward if both input and weight gradients are required. Count each use, including tied output weights; embedding lookup is not a dense matrix product. Add biases, normalization, activation, softmax, loss, optimizer, recomputation, padding, communication separately. Do not count parameter number as active weight count without verifying actual calls.

For causal attention with context T and inclusive accessible-key cap W (W <= T), P = W*T - W*(W-1)/2 query-key pairs per sequence. QK and AV matmuls cost 4 P d_query forward, approximately 8 P d_query backward for both operand gradients, per layer per example. This is logical active-pair work, not necessarily executed kernel FLOPs (tile padding, dense masking, FlashAttention recomputation). GQA reduces K/V projection width but not the query-head pair term. Sum each layer separately; include window semantics, variable sequence lengths and segment boundaries. A dense unmasked implementation may instead execute T*T pairs. Report both conventions when relevant.

COG: source-level component inventory must explicitly account for local operators, recurrent/scan steps, state reads/writes, routing candidates, memory update contractions, output skill, and state-dependent branch occupancy. Derive forward/backward including recurrence differentiation, scan work/depth, recomputation and optimizer; profile actual kernels and reconcile unsupported profiler operators. No COG FLOP estimate follows from these Transformer equations.

## Required experiment receipts
For each exact model/source/config: unique total/trainable/nonembedding parameters and per-token active operator usage; native and shared tokenization/packing; context and batch distribution; symbolic logical FLOPs by operator and forward/backward phase; GPU profiler coverage and uncovered ops; precision/device, synchronized step times, actual target throughput, peak allocated/reserved memory, optimizer and checkpoint time. Report tuning compute as well as fit compute. Inference: separate prefill and cached decode, bytes/s and tokens/s, output quality and state/cache memory; no oracle path. No GPU profile or confirmatory training completed by writing this note.
