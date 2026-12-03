"""Build an exact-number report from independently verified GPU summaries."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
r=json.loads((HERE/'GPU_VERIFIED_SUMMARY.json').read_text())
cells={(c['method'],c['batch'],c['length'],c['mode']):c for c in r['cells']}
ratios={(c['method'],c['batch'],c['length'],c['mode']):c for c in r['relative_to_native']}
methods=['native_chunk32','pair_free_serial','pair_free_affine32','indexed_fixed_route_scan']
labels=['Original chunk32','Pair-free serial','Pair-free affine32','Indexed, supplied routes']
def c(m,b,t,mode):return cells[(m,b,t,mode)]
def ms(m,b,mode):return c(m,b,512,mode)['median_wall_seconds']*1000
def d(m,b):return c(m,b,1,'decode_128_carried_steps')['median_wall_batch_step_microseconds']
def ratio(m,b,t,mode,field):return ratios[(m,b,t,mode)][field]
text=f'''# COG007: verified GPU operator results

The private Tesla T4 run completed all **40 measurement cells** and **8 CUDA parity cases**. The pair-free serial recurrence improved isolated carried decode, but its reference prefill and backward were substantially slower. The affine scan did not improve either measured prefill speed or training memory. The indexed specialization was faster for prefill, with supplied addresses and a different structural function.

These are measured memory-operator results. They do not establish better goal retention, task completion, a learned sparse router, or a full-model serving speedup. No model was trained in this run.

Provider: [{r['provider']['kernel_ref']}]({r['provider']['url']}), kernel {r['provider']['kernel_id']}, version {r['provider']['version_number']}. Torch {r['runtime']['torch']}, CUDA {r['runtime']['cuda']}, float32, key width 24, value width 32. Measurement duration **{r['measurement_wall_seconds']:.2f} seconds**; driver duration **{r['driver_wall_seconds']:.2f} seconds**.

## Latency

Median synchronized wall time across five repetitions after three warmups. Prefill and forward-plus-backward process 512 events per stream. Decode is the mean batch-step latency within each 128-step carried-state repetition, reported at the median repetition. Batch 16 figures are per batch step, not per individual stream.

| Implementation | Prefill B1, ms | Prefill B16, ms | Forward+backward B1, ms | Forward+backward B16, ms | Decode B1, µs/batch step | Decode B16, µs/batch step |
|---|---:|---:|---:|---:|---:|---:|
'''
for m,label in zip(methods,labels):text+=f'| {label} | {ms(m,1,"inference_prefill"):.3f} | {ms(m,16,"inference_prefill"):.3f} | {ms(m,1,"forward_backward"):.3f} | {ms(m,16,"forward_backward"):.3f} | {d(m,1):.2f} | {d(m,16):.2f} |\n'
text+=f'''
For the same dense recurrence, serial decode was **{ratio('pair_free_serial',1,1,'decode_128_carried_steps','speedup_vs_native'):.2f}× faster at batch 1** and **{ratio('pair_free_serial',16,1,'decode_128_carried_steps','speedup_vs_native'):.2f}× faster at batch 16** than calling the original chunked implementation for one event at a time. This supports a specialized decode implementation of the same model. It does not require adding another architecture.

That result reverses for prefill: serial was **{ratio('pair_free_serial',1,512,'inference_prefill','wall_time_over_native'):.2f}× / {ratio('pair_free_serial',16,512,'inference_prefill','wall_time_over_native'):.2f}× slower** at batches 1/16. Forward-plus-backward was **{ratio('pair_free_serial',1,512,'forward_backward','wall_time_over_native'):.2f}× / {ratio('pair_free_serial',16,512,'forward_backward','wall_time_over_native'):.2f}× slower**. The current serial reference is therefore not an efficient complete replacement across execution modes.

The pair-free affine32 scan was **{ratio('pair_free_affine32',1,512,'inference_prefill','wall_time_over_native'):.2f}× / {ratio('pair_free_affine32',16,512,'inference_prefill','wall_time_over_native'):.2f}× slower** for prefill. Its feature-space matrix composition removes token-pair matrices but adds substantial computation and intermediates.

## Allocated memory

Below are peak allocation increments over each trial's live baseline at batch 16. They include outputs and, in the backward mode, retained differentiation intermediates and gradients. The baseline includes fixture inputs and persistent CUDA allocations already initialized by this process; increments are not total GPU use or full-model training memory. MiB means 1,048,576 bytes; KiB means 1,024 bytes.

| Implementation | Prefill 512 peak increment, MiB | Forward+backward 512 peak increment, MiB | Returned prefill state backing, KiB | Decode peak increment, KiB |
|---|---:|---:|---:|---:|
'''
for m,label in zip(methods,labels):
 a=c(m,16,512,'inference_prefill');b=c(m,16,512,'forward_backward');dd=c(m,16,1,'decode_128_carried_steps')
 text+=f'| {label} | {a["max_peak_increment_bytes"]/2**20:.3f} | {b["max_peak_increment_bytes"]/2**20:.3f} | {a["max_returned_state_backing_storage_bytes"]/1024:.0f} | {dd["max_peak_increment_bytes"]/1024:.1f} |\n'
text+=f'''
Logical state is **3 KiB per stream**, or 48 KiB for batch 16, for every arm. Affine prefill returns a view retaining its 32-event chunk, so its actual directly retained backing is **32× the logical state**: 96 KiB per stream or 1.5 MiB at batch 16. Copying the final state into compact storage could remove that retained-view overhead, but that change was not tested here and would not by itself remove training intermediates. Affine32's batch 16 backward peak increment was **{ratio('pair_free_affine32',16,512,'forward_backward','peak_increment_over_native'):.2f}×** the native operator's increment.

The supplied-route indexed scan was **{ratio('indexed_fixed_route_scan',1,512,'inference_prefill','speedup_vs_native'):.2f}× / {ratio('indexed_fixed_route_scan',16,512,'inference_prefill','speedup_vs_native'):.2f}× faster** for prefill at batches 1/16, but used **{ratio('indexed_fixed_route_scan',16,512,'inference_prefill','peak_increment_over_native'):.2f}×** the native batch 16 prefill peak increment. Its in-place decoder had the lowest decode increment, while its decode latency was higher than the dense serial implementation. Sparsity therefore did not win every measured cost.

## Verification and interpretation

Independent verification checked **{r['provider_files_verified']} provider files** against the returned SHA-256 index, all 4 executed source files against the frozen launch payload, all 40 cell identities against the planned grid, all 200 raw recorded samples, and every reported median/peak/increment against those samples. Each standalone cell matches its entry in the aggregate results. CUDA parity checked dense outputs, final states and all five dense input gradients, plus the indexed specialization's three continuous gradients and in-place decode. Maximum recorded absolute errors were **{r['parity']['max_output_absolute_error']:.3g}** for outputs, **{r['parity']['max_state_absolute_error']:.3g}** for state, and **{r['parity']['max_gradient_absolute_error']:.3g}** for gradients. The executed elementwise tolerance was atol=rtol=5e-4.

The indexed arm excludes learning or computing routes. Its prefill includes sorting and three host-synchronizing validation checks; the in-place decoder has different validation overhead. All methods exclude query/key/value projections and model layers. Method order is fixed and the run uses one GPU and five repetitions per cell. These results characterize the exact FP32 reference implementations; they do not establish a fundamental architectural limit or an optimized-kernel ranking.

The next justified engineering step is to integrate the exact serial one-event update into a separately tested decoder and measure full-controller serving with unchanged weights. Efficient pair-free prefill remains unresolved. Any learned indexed variant still needs training and closed-loop task evidence before its operator timings can support an architectural claim. The separate 008 goal-use experiment addresses that behavioral failure; this 007 run cannot resolve it.

Machine-readable results: `GPU_VERIFIED_SUMMARY.json`. Reproduction of verification: `python cog_pair_free_007/review_20261203/verify_gpu_results.py` after restoring the complete provider output. Raw results remain under `cog_pair_free_007/remote_output/cog-pair-free-007/measurements/`.
'''
(HERE/'GPU_RESULTS_REPORT.md').write_text(text)
print('wrote',HERE/'GPU_RESULTS_REPORT.md')
