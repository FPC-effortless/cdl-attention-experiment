# COG-LM-PREFIX-001 — matched real-text prefix comparison

The native COG-TRI checkpoint and a parameter-near-matched causal Transformer with its normal KV cache completed the [predeclared development comparison](https://github.com/FPC-effortless/cdl-attention-experiment/blob/8af8be823ec8bf139333e24718e0387261538505/research/cog-lm-prefix-001/README.md). Verified successful completion; both checkpoint digests, draw digest, recorded training/data settings, exact evaluation panel, and all 256 paired target rows match. Native was trained in CONTEXT-002; the Transformer was the sole new fit, with 1,200 updates, identical sampled WikiText windows, 4,915,200 target bytes and the same numeric policy on RTX PRO 6000 Blackwell. Parameters: 16,996,100 native, 17,004,200 attention. Matched data/updates, not equal training FLOPs.

| Scored final-word bytes, lower is better | Native COG | Cached TRI attention |
|---|---:|---:|
| Full context | 3.67047 | 3.58819 |
| Prefix carried into suffix | 3.67048 | 3.58820 |
| Same suffix, prefix reset | 3.67663 | 3.61693 |
| Reset minus carried, positive favors prefix | 0.00615 | 0.02873 |

Units are bits per target byte, not percent word accuracy. The 10,000-resample passage-bootstrap 95% intervals, conditional on this single paired training seed, are **[0.00311, 0.00924]** for native prefix benefit, **[0.01581, 0.04170]** for attention prefix benefit, and **[0.03020, 0.13344]** for the full-context native-minus-attention gap (+0.08229). The attention point estimate for prefix benefit is about 4.7 times native's. The 202 distant-repeat targets show the same ordering. These scores use teacher-forced authentic story endings; only the selected development panel was scored. No greedy claim, general factual reasoning, or sealed-test qualification.

Full versus streamed score differences were very small in aggregate (less than 0.00001 BPB for each); max individual logit differences were 0.00390 native / 0.00344 attention. On the separate 60 WikiText development articles the ordering was reversed (1.91976 native vs. 1.94292 attention BPB). Thus the ordinary average language loss and ability to exploit earlier discourse are distinct here. No end-to-end serving or performance claim follows.

**Development decision.** Preserve native next-byte generation and bounded memory. The stronger evidence is that useful long-range context is reaching the output less effectively, not that one particular memory component is proven at fault. Test one tightly matched native internal change at a time, preserve the current working checkpoint, and require both an absolute full-context improvement and an independently measured context benefit without hurting ordinary continuation. Private checkpoint and per-passage records are kept outside this repository.
