# COG007 isolated operator GPU experiment

Status: prepared, not executed by this workstream. The root coordinator owns any external submission and its receipt.

The experiment measures the existing dense recurrence and two algebraically equivalent pair-free implementations on the same CUDA device. It separately measures the fixed one-hot indexed specialization. There is no optimizer update, learned fit, upstream projection/routing computation or task-capability claim.

Run `gpu_measure.py --output OUTPUT --device cuda:0 --max-seconds 600` on CUDA. It rejects a CPU fallback. The planned private provider job has a 900-second wall cap; that launch limit is enforced by the coordinator's wrapper, not this script alone.

The frozen measurement grid has 40 cells:

- Batch sizes 1 and 16; prefill lengths 128 and 512; key width 24 and value width 32; float32.
- Original chunk32, pair-free serial, pair-free affine chunk32, and indexed fixed-route scan.
- Inference prefill and forward-plus-backward for every combination.
- An additional 128 carried one-event decode steps for each method and batch size. Indexed decode uses the in-place gather/scatter implementation.
- Three warmups and five recorded repetitions per cell. No selection of the fastest individual timing.

The script verifies outputs, final states and all five dense input gradients on three random GPU cases before measurement. It additionally checks the one-hot indexed scan's three continuous gradients and in-place decode outputs. Integer address selection has no gradient in this supplied-route specialization.

Measurements record synchronized wall time, CUDA event elapsed time, baseline allocated bytes, peak allocated bytes and the peak increment over baseline. Returned state logical bytes and actual backing-storage bytes are both recorded: affine prefill retains a view of its final chunk. The allocation baseline contains the fixture inputs; the increment excludes that baseline but does not purport to be a full-model training footprint. Caching-allocator reserved memory is not reported as allocated memory.

Each completed cell is saved atomically and printed to standard output. A deadline interruption preserves completed cells, marks the panel incomplete, and does not report an interrupted cell as completed. CUDA OOM is a failed cell, not a successful timing. Other errors stop the run with a recorded error. Partial panels are not fair completed comparisons.

The indexed arm is explicitly a different structural specialization with supplied routes. Its cheaper gradient set and excluded route construction must remain visible; it cannot be advertised as an equal-capability replacement for the dense model. All measurements are isolated operators, not general serving performance or long-agent memory evidence.
