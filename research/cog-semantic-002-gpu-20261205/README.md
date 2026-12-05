# COG-SEMANTIC-002: event binding under competing clauses

COG-SEMANTIC-001 reached ceiling for one event per input. This fixed-budget
follow-up compares local and attention encoders, each with global marginal
selection versus joint tuple selection within observable punctuation groups.
The exact matcher and single-field writer are shared. Semantic roles and
confirmed clause indices are never supplied. The clause grouping is an
explicit structural bias from punctuation, not learned clause discovery.

Both clauses describe plausible transfers to different people for different
objects. Only one is confirmed. Swap confirmation by exchanging status
words (same bag of words), exchange clause order, paraphrase the actual
transfer, reverse its roles, and present neither event as confirmed.
An invalid mixture of an object from one clause and person from the other
is counted separately from an entirely wrong event, general abstention and
collateral writes. Training sees prefix status labels and trailing labels;
the new subordinate construction is held out across all training runs.
The status words themselves are familiar, and the grammar synthetic.
Release gate: at least 95% strict family accuracy per seed on the held-out
sentence panels and at least 99% on the status-swap pairs and no-write
views, with attention and local measured on identical inputs. No conclusion
about general language, model-wide throughput, or hardware.

Training positions and event tokens are seen, but no candidate selection
oracle is available at runtime. Exact lookup and a parser serve as fixture
validation only. Both events are authoritative only when confirmed; unlike
a real document, no source hierarchy or chronology overrides that signal.

Run `python clauses.py` for a CPU preflight or call `clauses.run()` in a
CUDA environment. This repository is standalone and the notebook embeds
both Python modules. Retain the JSON output and its content hash.
