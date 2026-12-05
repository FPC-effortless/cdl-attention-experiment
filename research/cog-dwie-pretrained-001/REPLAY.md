# COG-DWIE-PRETRAINED-001: replay

This is a practical pretrained reference, not a parameter-matched
architectural ablation and not a leaderboard claim. The earlier
[DWIE study](../cog-dwie-001/REPORT.md) compared matched from-scratch
encoders and fixed-proposal relation scorers. This reference uses the
exact same entity alignment rules, 64 learned relation classes, and
100 gold test article IDs. The evaluator sees annotations to score
predictions; entity proposals and relation inputs are computed from
raw article tokens.

Reproduce the parent DWIE dataset and code using that study's
REPLAY.md. In cloud scratch, put this directory beside
`cog-real-relations-002`; its generated benchmark should be at
`cog-real-relations-002/dwie-benchmark`. Model sources:
[sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41).
The model is initialized from this released pretrained checkpoint,
kept frozen, and applied to 256-wordpiece windows with 64-wordpiece
overlap. Select each token's contextual vector from the window where
its first local piece is farthest from a boundary. Build the same
entity span and directed pair heads from raw contextualized tokens.
No claim is made about pretraining overlap with the corpus.

On Python 3.12.16 with PyTorch 2.10.0+cpu and NumPy, from this directory:
```sh
python -m pip install 'transformers==4.57.1' 'tokenizers==0.22.2'
mkdir -p weights
rev=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
for f in config.json model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt; do
  curl -fL "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/$rev/$f" -o "weights/$f"
done
sha256sum -c MODEL_SHA256SUMS
TOKENIZERS_PARALLELISM=false python -u pretrained.py --threads 3 --epochs 8
python compare.py
python diagnose.py
TOKENIZERS_PARALLELISM=false python profile_pretrained.py --arm paired
TOKENIZERS_PARALLELISM=false python profile_pretrained.py --arm cog
TOKENIZERS_PARALLELISM=false python profile_pretrained.py --arm minilm
```

Frozen features are computed once per document and cached in fp16 for
training. The model selection rule and classification-threshold grid
use dev only. The practical baseline uses a larger frozen encoder and
a separate eight-epoch budget for its learned head. The inference
profile recomputes encodings on every article and includes span/pair
prediction and materialization; it excludes evaluator-only annotation
alignment and disk loading. Separate-process peak RSS includes Python,
libraries and test input; it is not isolated activation memory.
The private handoff has the three trained heads, scores, and per-article
prediction IDs, not the original corpus text, text-derived features,
or the publicly obtainable pretrained model weights.
