# Replay: COG-GROUNDED-READER-002
Obtain the author-released train/dev archive: https://quoref-dataset.s3-us-west-2.amazonaws.com/train_and_dev/quoref-train-dev-v0.1.zip. The model pass reads only the dev member. No protected test split was opened. Use the dataset citation at https://aclanthology.org/D19-1606/.

On Python 3.12 install torch 2.10, transformers 4.57.1 and scipy 1.15.3. Cache the tokenizer/config and safetensors of deepset/minilm-uncased-squad2 exactly at 934656cdda79824eabf503ed56e15c01ddbdbe3f, write that SHA to MODEL/REVISION, and verify the model and dataset hashes against results/manifest.json. Scores replay offline:
```sh
python run.py upstream.zip MODEL results
python audit_overlap.py LOCAL_SQUAD.json LOCAL_DWIE.jsonl.gz upstream.zip results/OVERLAP.json
python score.py upstream.zip results
```
The audit reads the original private COG run inputs only if available; the archived public OVERLAP.json is sufficient to replay scores without them. No screen is a guarantee against general pretraining contamination. Upstream scoring sources are the unchanged quoref.py and drop.py from https://github.com/allenai/allennlp-models/tree/b1f372248c17ad12684d344955fbcd98e957e77e/allennlp_models/rc/tools, stored privately; download as official_quoref.py and official_drop.py if needed. Per-question raw span predictions are archived privately, not committed in public.
If interrupted, resume at a complete ordered inference batch with `python run.py upstream.zip MODEL results 6 --resume`. Build and verify the archive with `python pack.py` and `python verify_result.py`.
