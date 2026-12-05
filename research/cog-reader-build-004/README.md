# COG-READER-BUILD-004

End-to-end attention-free COG document question answering. Both arms use the identical tokenizer, identical Quoref train sample draws and shared-weight forward/reversed passage encoding with the question prefix retained. Both train the full backbone and the same span head. The native arm uses the existing COG convolution/recurrent-memory stack; the comparison uses full GQA. The optional native warm-start lane is explicitly not used to judge architecture parity, because the historical attention counterpart was not pretrained on the same trace.

```sh
python reader.py train quoref.zip tokenizer.json output --seed 17 --steps 2400 --batch 16
python score.py quoref.zip output/free-17.pt MISMATCH.json output/free-17-dev.jsonl
python score.py quoref.zip output/gqa-17.pt MISMATCH.json output/gqa-17-dev.jsonl
python reader.py answer output/free-17.pt document.txt "Who is named in the document?" --device cuda
```

Quoref official train/dev archive SHA-256: `aacde0863c04ba6e9ab46995ea844a5b0c6cea58a77ab6fd86a128e33a3ad8fb`. Source: https://quoref-dataset.s3-us-west-2.amazonaws.com/train_and_dev/quoref-train-dev-v0.1.zip. Extract tokenizer from the prior COG–JEPA archive; the program enforces its SHA-256. Use the fixed mismatch map from grounded-reader-002 or reproduce it using that study's pinned code. No hidden test. Training skips unmatched source offsets and does not treat multi-span sets as aliases. Negative windows come from real supplied passages. Inference emits one exact source span, location, window count and ranking score. No answer offsets or span hints enter the inference path.

PyTorch, NumPy, SciPy, tokenizers. CUDA is mandatory for runs other than a one-step CPU software smoke check on real training examples. The primary evaluation uses all official DEV questions including multi-span, with separate single/multi figures. Initial absolute score gates: at least 30% exact and +20 pp over mismatched evidence; comparable quality is at least 95% of the matched attention EM provided both models clear the absolute gate. These criteria are not measured results.

The model is a bounded-window reader. Both arms re-encode the passage at inference and process the full window list. No cross-window memory, multiple-span decoding, durable knowledge revisions, or hardware advantage is claimed. Report actual wall time and peak device memory separately from nominal parameters; equal parameter count/data exposure do not imply equal physical compute.
