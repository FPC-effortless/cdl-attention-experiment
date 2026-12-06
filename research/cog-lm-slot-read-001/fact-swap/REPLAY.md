# COG-LM-FACT-SWAP-001 replay
No training, architecture change, or access to labels on the free-generation path. Use the three exact inference weights from COG-LM-SLOT-READ-001, hash-checked by eval.py. Place these and the two source files at the paths in eval.py (or update the path constants). The TRI source is pinned in molab_latency.py and slot_read.py verifies the parent blob. Use Python 3.12 and PyTorch 2.10 CPU for the answer replay.

Generate the panel locally from the authors' CLARK-News release at b93f898780b3cf40fedd4e9a00c51af9a27688bc. Do not redistribute the article text or raw questions; raw results contain hashed identifiers and generations.

    python panel.py /path/to/ERASE/CLARK_news/full /tmp/cog-fact-panel.json
    python eval.py /tmp/cog-fact-panel.json RESULTS.json

In the supplied-evidence diagnostic, contrast two published news excerpts selected through the release's evidence annotations. The source passages differ naturally in more than one word. This is not an isolated one-token edit or autonomous retrieval. No answer candidates go in the prompt. Separately score both dated answer candidates under the identical prompt, mean log probability per byte. A strict flip requires preferring the old answer with old evidence and the new answer with new evidence. Free greedy generation checks a normalized canonical answer prefix in 48 bytes and is scored independently.

Use the unchanged final question and answer cue for both old and new sources. Compare an immediately preceding excerpt with the same excerpt followed by 512 identical authentic unrelated news bytes, then serialize and restore the state and ask the question, without replay. Check full vs resumed numerical parity for the first three pairs in each arm and condition. Reset is question only; both variants are mathematically identical, checked to 1e-5 and represented once to avoid random numerical ties. Neither result evaluates an in-session overwrite, unrelated stable facts, arbitrary unseen contexts, independent seeds, or official test performance.

Re-run GPU timing with molab_latency.py in the original notebook. This is ordinary eager batch-one forward decode, synchronized over each 64-byte block after prefill, excluding prefill, sampling, tokenization, and application/transfer costs. It uses fixed timing bytes, not test answers. p95 is the 95th percentile of block-average latency, not of single-token service latency.
