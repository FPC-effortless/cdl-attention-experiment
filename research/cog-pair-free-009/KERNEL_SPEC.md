# 009: fused serial implementation candidate for native COG memory

Status: prepared inference-only CUDA code. CPU algebra/derivative checks, actual kernel-body interpretation on CPU, and offline sm75 compilation have run; CUDA execution and performance have not been validated. No model fit or external job was submitted by this workstream. The frozen007 and008 studies are unchanged.

This candidate computes the existing COG delta operator. It adds no attention layer, SSM block, transformer component, learned parameter, state coordinate or routing mechanism. The tested operator itself is a dense associative memory; fusing it does not establish learned sparsity or better agent-task capability.

The007 GPU result motivates changing implementation: eager serial evaluation removed event-pair products but incurred many per-event launches and was much slower for prefill. Its one-event decoding was faster than the original generic chunk implementation. The affine pair-free alternative spent more arithmetic and storage on dense feature-space transition maps. This candidate keeps the serial algebra and moves its event loop into one GPU kernel.

## Exact operation

For key/query vectors $k_t,q_t\in\mathbb R^K$, value $v_t\in\mathbb R^V$, gate $\beta_t$ and state $M_t\in\mathbb R^{K\times V}$:

\[
e_t=v_t-M_{t-1}^{\mathsf T}k_t,\qquad
M_t=M_{t-1}+\beta_t k_t e_t^{\mathsf T},\qquad
y_t=M_t^{\mathsf T}q_t.
\]

The read is after the current write. Key/query/value projections and gate generation remain upstream and are excluded from the operator. The implementation does not clamp, normalize, or reinterpret these inputs.

Each value coordinate evolves independently given the common key and gate. For a value-coordinate subset $J$, its state $M_{:,J}$ needs only $v_J$ and its own previous state. Consequently one program can own one batch item and one value tile, process all events serially, and write a disjoint output/final-state tile. No inter-program synchronization or atomic update is needed. Each program loads its state once, carries it through the event loop, and stores the final state once. Hardware register residency is intended, not yet demonstrated; compiler metadata and measured spills must be checked.

`fused_forward.py` uses a two-dimensional launch grid over batch items and value tiles. Default tile width is16 and four warps; widths8/16/32/64 are explicit candidates. Contiguous CUDA float32 inputs are required. Key width is padded to a power of two, with masked loads/stores. The wrapper returns a separately allocated, contiguous final state and never overwrites an input. Inference mode or `no_grad` is mandatory. No automatic fallback silently creates an untrained or different operator.

## Work and storage

| Quantity | Candidate requirement |
|---|---|
| Arithmetic | $O(BTKV)$; serial dependence across $T$ remains |
| Carried state | $BKV$ scalars, independent of sequence length |
| Returned sequence | $BTV$ scalars; this grows with sequence length |
| Intended per-program live state | Padded key width times value-tile width |
| Event-pair matrices | None |
| State-history tensors in inference | None |
| CUDA backward | Not implemented or exposed |

For the007 fixture $K=24,V=32$, float32 carried state is3072bytes per batch item. This is the isolated operator's state, not the full COG controller footprint. Final-state backing storage is allocated for exactly that state, avoiding the affine reference's retained chunk view. Real total memory must also include inputs, outputs, compiler workspace, allocator state, any register spills, and the surrounding model.

The candidate may still perform poorly at small batch sizes because it launches few independent programs and retains a serial time dependency. More value tiles increase parallelism but duplicate key/query/gate loads. A large tile can reduce occupancy or spill. Fewer kernel launches alone is not a measured speedup.

## Analytical backward reference

Let $h_t=\partial L/\partial y_t$ and let $G_t$ be the incoming state cotangent from later events and the final-state loss. Define

\[
D_t=G_t+q_th_t^{\mathsf T},\qquad
a_t=\beta_tD_t^{\mathsf T}k_t.
\]

Then reverse mode is

\[
\begin{aligned}
\nabla q_t&=M_th_t, & \nabla v_t&=a_t,\\
\nabla\beta_t&=k_t^{\mathsf T}D_te_t, &
\nabla k_t&=\beta_tD_te_t-M_{t-1}a_t,\\
G_{t-1}&=D_t-k_ta_t^{\mathsf T}.
\end{aligned}
\]

Initialize $G_T$ with the final-state cotangent. These expressions need no inverse and no division by $1-\beta_t\|k_t\|^2$, which may be zero. At gate zero the key/value update gradients vanish, but the gate gradient may remain nonzero. `reference.analytical_vjp` implements these equations without attaching a custom CUDA backward.

The simple reference recomputes and retains every state, costing $O(BTKV)$ storage. `reference.checkpointed_vjp` additionally stores a pre-state once every $C$ events, then recomputes at most $C$ states in one reverse chunk. It uses

\[
O\!\left(BKV\left(\lceil T/C\rceil+C\right)\right)
\]

retained forward-state storage and evaluates the forward transition twice per event overall. Reverse gradients use the same equations. This strategy preserves serial work and is still a PyTorch correctness reference, not a CUDA training implementation. Inputs, cotangents, input-gradient arrays, the state adjoint and arithmetic temporaries must be counted separately. A fixed chunk size still leaves checkpoint storage growing with $T$; $C\approx\sqrt T$ balances the two state-storage terms. Bounded inference state is not bounded training memory.

## Verification and next gate

`test_candidate.py` passed seven test groups. It checks all five analytical input gradients against FP64 autograd on seven shapes including empty sequences, gates zero/one and length128; compares outputs, final states and gradients directly with the frozen original native operator on three shapes; checks directional finite differences with unnormalized keys; and checks value partitioning, causal streaming, input preservation and inference-only guards. Thirty additional length/chunk combinations check the checkpointed gradients and actual backing storage of the retained forward-state tensors. Maximum all-input-gradient error was $1.14\times10^{-13}$ across these CPU checks.

For the CPU FP64 fixture $B=2,T=128,K=24,V=32,C=16$, checkpoint/recomputation retained at most24 unique forward-state tensors (294,912bytes), compared with129 states (1,585,152bytes) for a full history:5.375times less state-history storage. This is measured storage of that named tensor subset, not a claim about peak process memory or total training memory. Checkpointed gradient error was at most $8.53\times10^{-14}$ across the30 cases. These checks do not execute the Triton source.

`offline_compile.py` compiled15 length/shape/tile combinations to sm75 cubins with Triton3.9.0 on a CPU host. Reassembling the recorded PTX produced identical cubins. Assembler diagnostics reported22–64 physical registers per thread and zero spill loads/stores for these cases; full logs, PTX and cubins are retained. This establishes compilation for the T4 architecture, not device execution, numerical correctness or speed. The future GPU runtime may use a different Triton/compiler version and must rerun its own correctness gate.

`interpreter_validate.py` also passed24 cases using the documented Triton CPU/NumPy interpreter on the actual kernel body, including value tiles8/16/32/64, masked tails, zero/unit gates, empty input and length512. Maximum output/state error against the PyTorch float32 serial reference was $9.54\times10^{-7}$; input tensors and prefix/suffix guard regions remained unchanged. This is stronger indexing evidence than a separate reference alone, but it bypasses GPU compilation/execution and cannot establish GPU race freedom or hardware speed.

`gpu_validate.py` is a prepared CUDA-only correctness gate with18 shape/tile combinations, including non-power-of-two widths, empty input, tails, long prefill, zero/unit gates, unchanged inputs, independent final-state storage and streamed-prefix equality. Its planned grid uses tiles8/16/32 and four warps; the exposed tile64/eight-warp configurations are outside that GPU grid. It does not time performance, fit a model or submit a job. Failure leaves GPU validation unestablished; compilation success alone also does not establish output correctness.

After correctness passes, a separate matched operator benchmark should report prefill and carried decode for the007 shapes, compilation separately, synchronized wall/CUDA timings, allocator baseline and peak increment, retained state backing storage, and compiler register/spill metadata. It should include the original native and eager serial functions on identical dense inputs, vary method order, and report every planned case. A faster isolated operator must still be measured in the whole controller before any serving claim.

Implementation references checked against primary Triton documentation: [vector-add kernel and launch tutorial](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html), [dynamic range iterator](https://triton-lang.org/main/python-api/generated/triton.language.range.html), and [CPU interpreter](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html). The recurrence and backward derivation above are for the existing COG operator.
