# COG-FIDELITY-002: grounded alias writes

**Keep whole-token matching as a control and candidate, but do not qualify
the router for new wording.** It passed on new names and close spellings
under familiar grammar and failed all held-out alias edits in reverse wording.
All six fits completed on molab's NVIDIA RTX PRO 6000 Blackwell Server
Edition using torch 2.11.0+cu130. Shutdown confirmed.
Notebook (hosted copy in the private archive).

| Strict five-view families | Pooled comparison, seeds 107 / 113 / 127 | Learned token roles + exact lexical match |
|---|---:|---:|
| Literal | 196 / 201 / 349 | 384 / 384 / 384 |
| New aliases, familiar wording | 195 / 201 / 0 | 384 / 384 / 384 |
| Nearly identical public/alias spellings | 29 / 20 / 0 | 384 / 384 / 384 |
| Reworded alias statements | 0 / 0 / 0 | 0 / 0 / 0 |

Each seed saw the same 384 families per panel. A family is correct only if
every value in the 16-entry memory is correct for all five related edits;
the pooled 1,152 evaluations are not 1,152 independent families. Both
routes use the same exact-address write mechanism and literal shortcut.
The token candidate uses an engineered exact-match primitive together
with learned token weights; that does not constitute fully learned
string matching. Its training sees final-state supervision, which uniquely
constrains each correct action in this fixture.

The critical grounding swap keeps the same words and correction but
switches which earlier declaration links the alias to the record.
The token candidate got both paired writes right in 384/384 families per
seed on familiar and close-spelling panels. Removing the evidence reduced
correct alias edits to zero. Literal lookup alone handled the literal
and unsupported controls but did not perform the alias edits. The
deterministic fixture parser had previously passed 10,240 preflight views;
that result was not counted as learned accuracy.

On the reworded panel, the token candidate failed all three aliased writes
in every family of every seed (0/3,456 alias-edit evaluations), while all
unrelated literal corrections and unsupported no-write controls remained
correct. The metrics do not distinguish every wrong-address edit from a
missed update, so do not claim a specific false-write rate for that panel.
Unsupported names were absent from the retained evidence by construction.
Their rejection is not ambiguity or conflict resolution. Neither lane
tested open-domain identity or long-history discovery.

## GPU and chip co-design

Medians across seeds of synchronized median latency in milliseconds, with
already tokenized GPU-resident inputs and including routing and the final
overwrite:

| Variant | Batch 1 | Batch 32 | Batch 128 | Allocated / active parameters |
|---|---:|---:|---:|---:|
| Pooled vectors | 0.663671 | 0.704079 | 0.703930 | 10,387 / 10,387 |
| Token roles and exact match | 0.390537 | 0.406454 | 0.397835 | 10,387 / 9,187 |

The token approach takes about 41% less batch-one time on this eager GPU
comparison and carries the same 304 logical bytes: 16 padded keys/values plus
two packed evidence records. These exclude weights, live temporaries,
tokenization, I/O, and device-peak memory. This does not establish throughput
for a production system or a silicon win.

**Next:** keep matching and overwrite unchanged; vary only how the model
recognizes what an alias statement means. Separate word-order reversal
from unseen connective words with a factorial evaluation, add examples
where two pieces of evidence conflict, and require no unsafe write when
neither is decisive. Train on paraphrase variation but hold out complete
constructions so the next test cannot be passed by memorizing templates.
Do not scale history or commit an interconnect until the wording gate passes.

Raw notebook JSON SHA-256: `d3ee035619d35b3d3fd2a177c67b6d0559e9225836f3d527fe75e0ce97822782`.
Embedded ground.py SHA-256: `401e885be8cc256eaf3a51776d8e15b8a2d27463b3c2935`.
This document transcribes verified metrics, not full raw JSON. No checkpoint
was exported and nothing was published to GitHub.
