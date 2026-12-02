# COG native sparse FFN — implementation 001

This partitions the two existing COG feedforward layers into ten groups of 169 hidden units. The native recurrence, direct slots, associative delta-rule memory, local frontend, vocabulary projection and carried-state layout remain unchanged. No additional attention, Mamba, BDH or other sequence block is inserted.

**Status:** engineering implementation and checkpoint validation completed. No scientific fits, optimizer updates or language-quality evaluations were performed. The sparse modes change checkpoint outputs substantially and are not qualified replacements for the original trained model. Read `COG_Native_Sparse_Implementation_Report.md` for both positive and negative results.

## Reproduce

Tested with Python 3.12, PyTorch 2.5.1+cpu and NumPy. The source checkpoint was trained with PyTorch 2.11.0+cu130 on a T4; these checks do not reproduce that accelerator environment.

```bash
python -m unittest discover -s . -p test_grouped_ffn.py -v
python validate_checkpoint.py --checkpoint /path/to/cog-8242.resume.pt
python measure_saved_tensors.py --checkpoint /path/to/cog-8242.resume.pt
python benchmark_cpu.py --checkpoint /path/to/cog-8242.resume.pt
```

The unit tests require no trained checkpoint. The other scripts verify the exact checkpoint SHA-256 before loading with `weights_only=True`.

Retrieve the existing [COG040_TinyStories_Replication_8242.zip](https://chatgpt.com/library?file_id=libfile_fde3_f-44ae7868cd708191b05e8311d3dd496f_d6ad6c4f86c88191a55fed20a976a353&account_id=personal), then locate `cog-8242.resume.pt` within its seed-8242 terminal results. The checkpoint hash is `54f5195d2f7f9b09055810f10a1f4eb1e2d81ce983939ec1bccb0963093305e9`. The original checkpoint and optimizer are never overwritten. They are not duplicated in this source bundle or published as Git blobs. The linked archive's access permissions still apply.

## Files

- `grouped_ffn.py`: copied-weight dense, all-group, and selected-execution modes.
- `checkpoint_adapter.py`: audited reference reconstruction and FFN-only conversion.
- `test_grouped_ffn.py`, `test_results.json`: independent operation and autograd checks.
- `validate_checkpoint.py`, `checkpoint_validation.json`: actual checkpoint inference, streaming, restore, causality and backbone gradients.
- `benchmark_cpu.py`, `cpu_benchmark.json`: raw timing samples and runtime metadata.
- `measure_saved_tensors.py`, `memory_accounting.json`: retained saved-tensor storage, parameter and gradient accounting.
- `INDEPENDENT_REVIEW.md`: mathematical and implementation limitations.
- `NATIVE_DESIGN.md`, `analytical_costs.json`: preceding native-only design and operation accounting; proposed changes beyond the FFN are not implemented here.
- `reference/`: byte-identical source files needed to reconstruct the audited language-family checkpoint. Some historical source files define unused experimental classes; the reconstructed and measured path is two HH blocks with `with_side=False`.
- `historical/`: superseded preliminary timing evidence, retained with the reason for replacement.
- `initial_zero_tolerance_failure.log`: initial exact-zero causality assertion failure. FP64 and floating-point-tolerant checks explain and bound that discrepancy; no architectural causality repair was made.

## Usage and limits

```python
from checkpoint_adapter import load_reference, convert_ffns
model, receipt = load_reference('/path/to/cog-8242.resume.pt')
convert_ffns(model, mode='all_groups', active_groups=2)  # unit-weight dense compatibility
# mode='routed', active_groups=2 or 5 enables selective group execution.
```

`mode='dense'` reconstructs the original two matrix operations; `mode='all_groups'` sums every group with unit weight; both bypass routing. Routed mode uses selected coefficients `10*softmax(selected_scores)` and does not preserve the dense function, even when K=10 unless probabilities are uniform.

Persist mode, group count, active-group count, dtype and source identity alongside a grouped `state_dict`; these choices are configuration, not state-dict tensors. Reconstruct matching modules before loading. The adapter does not migrate the original AdamW state; a new optimizer or an explicitly tested moment-layout migration is necessary. All group weights and dense gradients remain allocated. Top-1 is rejected because this selected-softmax scheme would give it a constant coefficient and zero router-score gradient.

The eager Python dispatcher is not an optimized GPU kernel. No GPU, quantized serving, concurrent request scheduling, allocator peak, or end-to-end language-quality claim is supported by this package.
