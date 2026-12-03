# Independent009 GPU protocol review

Disposition: no blocking scientific or measurement defect found by an independent read-only review of `gpu_benchmark.py`, `SCHEDULE.json`, the launch driver, build script and plan.

The frozen grid has six unique workloads, three methods and eight interleaved rounds per workload:144 warmup/recorded trials yielding18 completed cells. Method order is shuffled in each round and the fused tile16 is fixed. Both numerical gates finish before steady-state timings. Exact workload validation compares every decoded output as well as final state and unchanged inputs.

Decode state reset, prepared contiguous inputs, latest-output-only timing, per-trial allocator baseline/peaks, and final-state backing storage have consistent scopes. Compile/cold-start records are separated from warmed comparison. No CUDA backward timing or model-fitting claim is introduced.

The reviewer noted that termination/log cleanup needs time beyond the child wait. The driver was corrected to reserve30 seconds within the750-second internal target; the provider900-second wall limit remains the hard safeguard. GPU compiler metadata and actual device correctness remain runtime gates, not claims inferred from the local review.

No external transfer, GPU submission or model fit was performed by this review.
