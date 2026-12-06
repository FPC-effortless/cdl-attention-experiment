# Development pilot 001 — acquired data and frozen evaluation contract

Prepared **6 December 2026 (Africa/Lagos)**. This panel is ready for runtime qualification and exploratory baseline inference. It is not a competitive confirmation set, a training dataset, or evidence that Woyengi beats a named model.

## Actual acquisition

- Dataset: [Masakhane AfriMMLU](https://huggingface.co/datasets/masakhane/afrimmlu).
- Immutable revision: `96f247619673906ae4c321a3232afc67b98ea57e`.
- HF split: `validation`; exact files: `data/{eng,hau,ibo,yor}/val.tsv`.
- Each file contains **83 records** with `subject`, `question`, `choices`, `answer`.
- Downloaded only these four validation files and the pinned README. No protected test file was downloaded or inspected.
- The resulting `pilot_dev.jsonl` contains **48 records**, 12 each in English, Hausa, Igbo and Yoruba. All questions, options and labels come from the source; none were generated or translated for this pilot.
- Size: **57,852 bytes**. SHA-256: `60c29ebc5a058d10e1c0aaf27cfdf648993392f73604c51a2cba7c0d10e739fd`.
- `acquisition_manifest.json` contains source URLs, original file hashes, source counts, immutable revision, acquisition timestamp and selection details.

## Licence and provenance decision

The pinned AfriMMLU README declares Apache-2.0. Its stated upstream MMLU repository has an [MIT licence](https://github.com/hendrycks/test/blob/master/LICENSE). Preserve dataset-creator attribution and the respective licence notices when distributing the derivative panel. This is an evaluation-only choice; it is not clearance to ingest arbitrary benchmark derivatives into commercial training.

AfriXNLI was initially inspected as an alternative. Its Apache-2.0 metadata conflicts with the [original XNLI CC-BY-NC-4.0 licence](https://github.com/facebookresearch/XNLI/blob/main/LICENSE). That uncertainty caused the switch before inference. Only AfriXNLI development files were inspected; no AfriXNLI rows were retained in this package or published. This corrects the earlier registry's reliance on the AfriXNLI metadata alone.

## Deterministic sample

Selection seed string: `woyengi-afrimmlu-dev-pilot-001:20261206`.

For each answer letter A, B, C and D, sort matching English validation row indices by SHA-256 of `seed + ':' + str(index)`, and take the first three. Combine the selected indices, sort numerically, and take those same indices from each language. All 83 `(subject, answer)` sequences match across the four pinned files, supporting structural alignment. This is not a native-speaker certification of translation equivalence.

Zero-based source rows: **0, 4, 5, 15, 16, 29, 39, 41, 42, 45, 72, 76**.

There are three correct answers of each letter per language. An always-A/B/C/D baseline therefore scores exactly **25%** on this panel. This panel is balanced by language and label, not by subject. Its 12 underlying questions contain five elementary-mathematics, two geography, three international-law and two microeconomics items.

## Exact row schema

| Field | Meaning |
| --- | --- |
| `id` | Unique language-specific example ID |
| `language` | `eng`, `hau`, `ibo` or `yor` |
| `session_id` | Unique language-specific ID, for starter-scorer compatibility |
| `source_group_id` | Shared across the four language versions of one underlying question |
| `task` | `text_exact` for scoring the canonical answer letter |
| `question`, `choices` | Original question and four options, unchanged after TSV parsing |
| `label`, `reference` | Correct letter A–D; never passed to the model |
| `prompt` | Frozen prompt containing only instructions, question and options |
| `subject` | Source subject label |
| `source_dataset`, `source_revision`, `source_split`, `source_path`, `source_row_index` | Trace to exact source |

## Frozen prompt and inference rules

```text
Answer the multiple-choice question below. Select the single best option.
Reply with exactly one letter: A, B, C, or D. Do not add an explanation.

Question: {original question}
A. {original option 1}
B. {original option 2}
C. {original option 3}
D. {original option 4}

Answer:
```

Use each model's recorded official chat template and disable optional thinking for this bounded pilot where supported. Preserve the entire prompt; fail if a context cap would truncate it. Keep model revision, tokenizer revision, precision, device, prompt token counts, maximum generation length and decoding settings in the run manifest.

Two distinct outputs are useful:

1. **Generation diagnostic:** generate the answer under identical fixed limits; keep raw text. Use a predeclared parser and count invalid/multiple answers as invalid and incorrect. This measures both answer selection and compliance with the requested format.
2. **Choice diagnostic:** compare A–D conditional likelihoods under the exact same prompt. A next-token comparison is valid only if each choice is a single context-compatible token; verify that property per tokenizer. Otherwise score complete candidate continuations or mark the diagnostic unavailable. Do not silently compare different tokenization rules. Keep generation and choice scores separate.

The parent runner owns the final exact parser and likelihood implementation; freeze that code before reading results. Do not alter prompts, selection or parser after viewing scores and call the result a fresh evaluation.

## Executable source loader configuration

To access only validation bytes with Hugging Face Hub, without downloading test splits:

```python
from huggingface_hub import hf_hub_download
import csv, io, ast, hashlib

REVISION = '96f247619673906ae4c321a3232afc67b98ea57e'
EXPECTED = {
    'eng': '64af5eb42e1df6c45e8adf312ba86b3166f6bb384c28d0a349dd758bd5e36cc8',
    'hau': 'e5b187c67d9ae6bb3fa0d07e81ccbb676327327735fc0cd4dd8233f61da67fe5',
    'ibo': '0780ef99b2a859763713cf267d6785615d192ed59fcdcdf7b15c493bdaab3107',
    'yor': '7787bf440975ee773237c833a35927a15ff492b98410e53fe3f4321de0c4818a',
}
data = {}
for lang, expected in EXPECTED.items():
    filename = hf_hub_download(
        repo_id='masakhane/afrimmlu', repo_type='dataset',
        filename=f'data/{lang}/val.tsv', revision=REVISION,
    )
    with open(filename, 'rb') as handle:
        raw = handle.read()
    assert hashlib.sha256(raw).hexdigest() == expected
    data[lang] = list(csv.DictReader(io.StringIO(raw.decode('utf-8')), delimiter='\t'))
    assert len(data[lang]) == 83
    for row in data[lang]:
        options = ast.literal_eval(row['choices'])
        assert isinstance(options, list) and len(options) == 4
        assert all(isinstance(option, str) for option in options)
        assert row['answer'] in {'A', 'B', 'C', 'D'}

seed = 'woyengi-afrimmlu-dev-pilot-001:20261206'
indices = []
for letter in 'ABCD':
    candidates = [i for i, row in enumerate(data['eng']) if row['answer'] == letter]
    candidates.sort(key=lambda i: hashlib.sha256(f'{seed}:{i}'.encode()).hexdigest())
    indices.extend(candidates[:3])
indices.sort()
assert indices == [0, 4, 5, 15, 16, 29, 39, 41, 42, 45, 72, 76]
```

The acquisition already ran using Python's standard HTTP/CSV libraries, and the actual selected rows are in `pilot_dev.jsonl`. The loader above is a reproducible configuration, not a claim that the optional `huggingface_hub` dependency was installed or tested in this acquisition process.

## Limits on interpretation

The 48 records are four translations of **12 underlying questions**, not 48 independent draws. Report counts and per-language accuracy, invalid outputs and measured runtime as exploratory point estimates. Each question changes a language's score by 8.33 percentage points. The language-specific `session_id` is a file-contract convenience; it must not be used to assert independence across translated versions. This pilot does not need confidence intervals, significance claims or a winner declaration.

English instructions can affect the measured language gap. Public pretraining contamination cannot be ruled out. The sample is too small and subject-limited to establish general Nigerian language competence, cultural competence, practical agent success or superiority to N-ATLaS/Hypa/AfroSLM. Its purpose is to make the first actual inference run reproducible and expose concrete failures before a larger, protected evaluation.

## Upstream MIT notice

Copyright (c) 2020 Dan Hendrycks

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

AfriMMLU publisher licence: [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Source creators retain their notices; this derived pilot does not relicense their data.

