# NEXUS-INFO-002: does adaptive backoff help at equal table memory?

I located and inspected the existing NEXUS-INFO-001 C++ archive, SHA-256
`4f97936c1e565bbf26d1aac008de11f2ab7ed2891b006afe3d6d735239314c5c`.
It used ten private transcripts and up to 2 KiB extra for backoff.
This is a separately implemented, budget-matched test on real
[DWIE Deutsche Welle articles](../cog-dwie-001/REPLAY.md).
It is not an exact rerun of its linear cutoff gate or the private texts.

## Fair comparison

Each stream had exactly the total count-table allocation shown below.
The specific-only predictor uses all available cells for the two-byte
context table. Both mixture arms spend 2 KiB on a shared general bit
prefix table and the rest on the **same** tagged context table. A count
gate uses weight `n/(n+k)` for the specific context. Its control uses
one fixed weight regardless of count. The final, strengthened fixed
grid includes 0% and 100% specific weight as well as 25%, 50%, 75%;
the initial smaller fixed grid was expanded before reporting to avoid
omitting general-only backoff. Both choices are selected on the pinned
88 development articles, not optimized per test article.

The final test used all 100 official articles, 332,761 verified UTF-8
bytes. An independent fresh-state decoder reconstructed every input
exactly and agreed on every replacement count in all **1,200** test
round trips. Output length includes the 12-byte header and final
partial-byte padding. The shared C++ codec, counters outside the
table, allocator and stream buffers are not part of the table budget.

| Total table | Specific only, bits/byte | Best fixed mix | Adaptive count gate |
| ---: | ---: | ---: | ---: |
| 4 KiB | 7.4912 | 4.5624 | 4.5615 |
| 6 KiB | 7.2573 | 4.5624 | 4.5571 |
| 16 KiB | 6.4475 | 4.5624 | 4.4743 |
| 64 KiB | 5.4739 | 4.5298 | 4.2905 |

At **4 KiB**, preferring the general predictor explained virtually all
the gain: the adaptive gate saved **37 bytes** versus general-only
across the entire test corpus. At **64 KiB**, the gate reduced actual
output by **5.28%** versus the strongest fixed mix on dev. Fixed and
gated mixtures made exactly the same number of replacements at every
budget; the gate changes trust, not what gets evicted. At 64 KiB this
was 485,869 replacements in both arms. The fixed mixture with zero
specific weight still maintains its allocated table so capacity and
replacement traces remain comparable. An optimized general-only codec
could omit those inactive cells, another reason not to require adaptive
state at the smallest budgets.

## Decision for Nexus

Keep a cheap conservative path available. Test a confidence-based
specialized read only after it exceeds that simple reference at equal
memory and timing budgets. The count-based codec does not establish
that a neural confidence gate preserves rare or corrected facts. Test
that next against true corrections, unfamiliar-but-correct facts,
stale records and abstention, with Veritas outside the architecture.
Neither a lower coding rate nor unchanged replacement counts licenses
persistent memory writes.

## Replay

Restore the verified original-text DWIE staging described in the
linked DWIE replay, then place this directory beside
`cog-real-relations-002`. The test uses `DWIE_MIRROR_CUSTODY.json`
and the original hashes to verify every article. The archive does
not contain newspaper text or the original private transcript files.

```sh
mkdir -p documents
g++ -O3 -std=c++17 -Wall -Wextra codec.cc -o codec
python -u trial.py
```

`RESULTS.json` contains rates, exact counts and paired document
bootstrap intervals. `PER_DOCUMENT.json` contains article IDs,
compressed sizes, replacements and exploratory timing, not content
or compressed streams. Timing was not controlled as a benchmark.
