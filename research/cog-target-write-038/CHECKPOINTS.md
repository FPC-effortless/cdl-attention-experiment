# Checkpoint restoration

The three epoch-state files contain the full 18-pass COG weights, AdamW state, optimizer settings and per-pass development history. To restore the ordinary model use scale037.model(seed,24,32)[0] and load the weights field strictly. To recreate baseline18-SEED.pt expected by compare.py, run baseline.py with these three epoch-state files already present in its experiment directory. With 18 passes recorded this loads and exports each model without further training. Adapt the epoch endpoint in baseline.py for a separately authorized longer continuation.

The byte checkpoint files contain trainable projection parameters only. Rebuild the COG-033 or COG-035 source checkpoint and apply the delta using the loading logic in bytecheck.py.
