# First compact language adapter: preparation 001

**Prepared, not trained.** This directory contains the actual frozen data and a
prospective Qwen3 LoRA runner. It records no model-quality gain or competitive win.

- [Training recipe and execution guide](TRAINING.md): exact base model, masking,
  optimizer settings, one-epoch/step/time limits, checkpoints and replay accounting.
- [Training and development data](data/README.md): 1,908 training pairs and 212
  development pairs, balanced across English, Hausa, Igbo and Yoruba, with Apache-2.0
  source attribution and measured contributor/length limitations.
- [Tokenizer qualification](masking_qualification.json): all selected rows fit the
  local check with the actual pinned tokenizer files; no pretrained weights loaded.
- [Runner](train_lora.py) and [focused engineering checks](test_train_lora.py).

The default committed schedule contains 120 optimizer updates, below the 200-step
ceiling. The 45-minute cumulative budget includes loading and checkpoints. These
are initial qualification settings; actual quantized GPU training remains untested.
Native-language review and a broader protected evaluation are still required to
support any comparative quality claim.

The unchanged-model [baseline pilot](../pilot_001/README.md) remains separate.
Its queued original must be resolved and its actual outputs assessed before
choosing the next training run. Existing research authorization is preserved;
this document does not allocate compute or request another permission.
