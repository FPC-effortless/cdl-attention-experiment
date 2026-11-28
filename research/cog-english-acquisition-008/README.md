# Controlled English acquisition with native COG, GQA and GRU

Seven independently trained panels compare native models on plain-text name–digit records and the same short English question. Each panel trains three architectures at seeds 9731, 9743 and 9769. Models start from their standard initializations. For each seed the eight practiced grids, digit assignments, order and selection of queried people are matched across panels and architectures. Each update presents two entire grids from complementary digit pairs. A four-update cycle repeats 64 times for 256 updates. Every cell is scored with unrestricted 288-way cross-entropy and the weight-one reversal objective from experiment 006. This is English-task-only training with repeated examples. The earlier schedule experiment also included symbolic tasks, language replay, longer prose and different practice frequency.

## Contrasts

- One record per question. The only presented fact belongs to the named subject. All four cells must be correct, but this panel permits direct digit copying. The two questions need different histories.
- Length-matched one-record control. Keep the target in exactly the position it occupies in the two-record prompt and replace the other entire record by an equal-length neutral field. There is only one digit to copy. This additional panel was chosen after seeing the first-seed one-versus-two difference, to check whether sequence length alone accounts for that difference.
- Two official records. The same history now supports two different questions; the second version exchanges their digits. The prompt uses a compact log field and the question “What code for Ada?” or its counterpart. Ten leading spaces before each name balance the length for the next contrast.
- Name–digit gap. Move the ten spaces before each name to just after its colon. The question, total byte count, nonspace string, record order and labels are identical to the two-record panel. This tests ASCII field alignment, distinct from intervening meaningful prose.
- Delay. Append a 12-byte neutral field between the two records and the question. Compare with the two-record panel to test this filled delay.
- Extra record. Replace the neutral field with an equally long official record about a third, unqueried person. Compare with delay to distinguish this content from length.
- Rumor. Replace the neutral field with an equally long “Fib” entry about the first queried entity. It sometimes repeats the true digit by chance. Compare with delay or extra record; changing both source and subject prevents uniquely attributing differences to source recognition. The same entry appears before both questions.

The protected memory controller in COG has a five-byte local input. In the two-record panel part of the name is locally visible at its digit. In the gap panel all ten spacer bytes separate the name and digit. Other recurrent paths can transmit name information in both cases.

## Outcomes

The immediate acquisition count marks each training grid ever solved in full immediately after the update that practiced it. The terminal count scores all eight training grids at the final weights. Each seed tests 64 configurations drawn from the remaining base name-pair, digit-pair and record-order combinations and the same configurations with four unseen names. Secondary records' digits can be repeated. All multi-record held prompt strings are disjoint from training. The one-record and neutral conditions can reuse individual prompts, since each input contains only a single name and digit and the apparent held grid also varies factors invisible to that input. Use the disjoint new-name panels for the stronger copy test. Raw results record the overlap count. No validation-set model selection was performed. At inference the trained model receives only the prompt bytes. The parser in verify.py checks labels only.

With the pinned sibling research directories, CPU PyTorch and NumPy, run from this directory:

```bash
mkdir -p results
python curve.py C 9731 two results/C-9731-two.json
python verify.py .
python verify.py . --done
python report.py .
```

The full matrix uses arms C, GQA and GRU, seeds 9731, 9743, 9769 and panels one, neutral, two, gap, delay, record, rumor. The evidence bundle contains all 63 JSON records including individual test outcomes and practice curves.
