# COG equal-training-time pilot

Five primary arms, three paired seeds (17, 29, 43), and one fresh 60-second schedule per fit. Validation uses the full development byte stream. This is synchronized training wall time on the recorded hardware, not equal FLOPs, energy or total lifecycle time. All 15 completed fits and all declared checkpoints are included.

![Measured loss and exposure](gpu_equal_time.png)

**Figure:** Left: validation BPB at the nominal 15/30/60-second boundaries, mean ± sample standard deviation across three seeds. Right: measured target-byte presentations against actual accumulated training time, including the crossing-update overshoot; error bars show mean ± sample SD in both coordinates. Faint dots show individual seeds. Lines connect observations only and do not estimate intermediate or future performance. The loss axis shows all three post-training checkpoints and their error bars; initialization is omitted from that panel and retained in full below.

## Means across seeds

| Arm | 15 s BPB ± SD | 30 s BPB ± SD | 60 s BPB ± SD | Final actual seconds, mean | Final targets, mean (M) |
| --- | --- | --- | --- | --- | --- |
| Native COG HH | 4.25443 ± 0.02276 | 3.40762 ± 0.04568 | 3.04203 ± 0.03845 | 60.119 | 11.065 |
| COG-Walsh | 4.49201 ± 0.06649 | 3.77597 ± 0.05980 | 3.43849 ± 0.03170 | 60.076 | 10.977 |
| COG-Band | 4.48816 ± 0.04838 | 3.72718 ± 0.06010 | 3.40070 ± 0.03567 | 60.077 | 10.934 |
| COG-Dense-Small | 4.52825 ± 0.06818 | 3.80154 ± 0.05070 | 3.45882 ± 0.03837 | 60.103 | 11.021 |
| Transformer A0 | 2.47537 ± 0.02173 | 2.18138 ± 0.01568 | 2.05191 ± 0.01621 | 60.006 | 118.292 |

## Initialization: every seed at 0 seconds

| Arm | Seed | Initial validation BPB |
| --- | --- | --- |
| Native COG HH | 17 | 8.135556 |
| Native COG HH | 29 | 8.045561 |
| Native COG HH | 43 | 7.858691 |
| COG-Walsh | 17 | 8.032199 |
| COG-Walsh | 29 | 8.088556 |
| COG-Walsh | 43 | 8.017122 |
| COG-Band | 17 | 8.037733 |
| COG-Band | 29 | 8.122869 |
| COG-Band | 43 | 8.192597 |
| COG-Dense-Small | 17 | 8.072016 |
| COG-Dense-Small | 29 | 8.073525 |
| COG-Dense-Small | 43 | 7.912100 |
| Transformer A0 | 17 | 8.016482 |
| Transformer A0 | 29 | 8.200260 |
| Transformer A0 | 43 | 7.987536 |

## Every measured checkpoint

| Arm | Seed | Nominal s | Actual s | Updates | Target bytes presented | Validation BPB | Overshoot s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Native COG HH | 17 | 15 | 15.013589 | 84 | 2752512 | 4.278148 | 0.013589 |
| Native COG HH | 17 | 30 | 30.109549 | 167 | 5472256 | 3.458158 | 0.109549 |
| Native COG HH | 17 | 60 | 60.163228 | 332 | 10878976 | 3.084510 | 0.163228 |
| Native COG HH | 29 | 15 | 15.016010 | 83 | 2719744 | 4.252352 | 0.016010 |
| Native COG HH | 29 | 30 | 30.155577 | 168 | 5505024 | 3.395421 | 0.155577 |
| Native COG HH | 29 | 60 | 60.043410 | 335 | 10977280 | 3.031994 | 0.043410 |
| Native COG HH | 43 | 15 | 15.016397 | 84 | 2752512 | 4.232778 | 0.016397 |
| Native COG HH | 43 | 30 | 30.126134 | 172 | 5636096 | 3.369280 | 0.126134 |
| Native COG HH | 43 | 60 | 60.150646 | 346 | 11337728 | 3.009591 | 0.150646 |
| COG-Walsh | 17 | 15 | 15.018168 | 84 | 2752512 | 4.503557 | 0.018168 |
| COG-Walsh | 17 | 30 | 30.102696 | 168 | 5505024 | 3.726487 | 0.102696 |
| COG-Walsh | 17 | 60 | 60.107044 | 338 | 11075584 | 3.414092 | 0.107044 |
| COG-Walsh | 29 | 15 | 15.138600 | 82 | 2686976 | 4.551976 | 0.138600 |
| COG-Walsh | 29 | 30 | 30.123804 | 165 | 5406720 | 3.842426 | 0.123804 |
| COG-Walsh | 29 | 60 | 60.038634 | 333 | 10911744 | 3.474316 | 0.038634 |
| COG-Walsh | 43 | 15 | 15.100953 | 85 | 2785280 | 4.420507 | 0.100953 |
| COG-Walsh | 43 | 30 | 30.159619 | 167 | 5472256 | 3.758990 | 0.159619 |
| COG-Walsh | 43 | 60 | 60.080891 | 334 | 10944512 | 3.427061 | 0.080891 |
| COG-Band | 17 | 15 | 15.089203 | 85 | 2785280 | 4.494523 | 0.089203 |
| COG-Band | 17 | 30 | 30.059554 | 170 | 5570560 | 3.736105 | 0.059554 |
| COG-Band | 17 | 60 | 60.089359 | 338 | 11075584 | 3.407003 | 0.089359 |
| COG-Band | 29 | 15 | 15.103253 | 83 | 2719744 | 4.533043 | 0.103253 |
| COG-Band | 29 | 30 | 30.010694 | 164 | 5373952 | 3.782318 | 0.010694 |
| COG-Band | 29 | 60 | 60.077884 | 328 | 10747904 | 3.432807 | 0.077884 |
| COG-Band | 43 | 15 | 15.054371 | 84 | 2752512 | 4.436917 | 0.054371 |
| COG-Band | 43 | 30 | 30.063556 | 167 | 5472256 | 3.663107 | 0.063556 |
| COG-Band | 43 | 60 | 60.063273 | 335 | 10977280 | 3.362302 | 0.063273 |
| COG-Dense-Small | 17 | 15 | 15.132022 | 85 | 2785280 | 4.572860 | 0.132022 |
| COG-Dense-Small | 17 | 30 | 30.016071 | 170 | 5570560 | 3.831750 | 0.016071 |
| COG-Dense-Small | 17 | 60 | 60.115811 | 337 | 11042816 | 3.473681 | 0.115811 |
| COG-Dense-Small | 29 | 15 | 15.097980 | 86 | 2818048 | 4.562124 | 0.097980 |
| COG-Dense-Small | 29 | 30 | 30.129156 | 170 | 5570560 | 3.829862 | 0.129156 |
| COG-Dense-Small | 29 | 60 | 60.135113 | 340 | 11141120 | 3.487536 | 0.135113 |
| COG-Dense-Small | 43 | 15 | 15.103936 | 84 | 2752512 | 4.449767 | 0.103936 |
| COG-Dense-Small | 43 | 30 | 30.030379 | 166 | 5439488 | 3.743007 | 0.030379 |
| COG-Dense-Small | 43 | 60 | 60.057638 | 332 | 10878976 | 3.415250 | 0.057638 |
| Transformer A0 | 17 | 15 | 15.002005 | 884 | 28966912 | 2.498963 | 0.002005 |
| Transformer A0 | 17 | 30 | 30.009457 | 1784 | 58458112 | 2.194250 | 0.009457 |
| Transformer A0 | 17 | 60 | 60.003712 | 3590 | 117637120 | 2.065253 | 0.003712 |
| Transformer A0 | 29 | 15 | 15.012380 | 902 | 29556736 | 2.470962 | 0.012380 |
| Transformer A0 | 29 | 30 | 30.006327 | 1809 | 59277312 | 2.163919 | 0.006327 |
| Transformer A0 | 29 | 60 | 60.002324 | 3621 | 118652928 | 2.033864 | 0.002324 |
| Transformer A0 | 43 | 15 | 15.011751 | 898 | 29425664 | 2.456176 | 0.011751 |
| Transformer A0 | 43 | 30 | 30.003391 | 1804 | 59113472 | 2.185972 | 0.003391 |
| Transformer A0 | 43 | 60 | 60.011757 | 3619 | 118587392 | 2.056615 | 0.011757 |

## Paired gap trajectories

Each gap is candidate BPB minus reference BPB for the same seed and nominal time. Negative favors the candidate. A negative 60-minus-15-second change means the gap moved toward the candidate; it is not, by itself, proof of catching up. Brackets are descriptive 95% paired t intervals with two degrees of freedom. Three seeds and multiple comparisons limit their interpretation; these are not sample-SD bars from the figure.

| Contrast | 15 s gap [t95] | 30 s gap [t95] | 60 s gap [t95] | Gap change, 60−15 s [t95] |
| --- | --- | --- | --- | --- |
| COG-Walsh minus Native COG HH | +0.23759 [+0.09616, +0.37902] | +0.36835 [+0.14171, +0.59498] | +0.39646 [+0.24931, +0.54360] | +0.15887 [-0.00093, +0.31867] |
| COG-Walsh minus COG-Band | +0.00385 [-0.04144, +0.04914] | +0.04879 [-0.08449, +0.18207] | +0.03779 [-0.03429, +0.10986] | +0.03393 [-0.07215, +0.14002] |
| COG-Walsh minus COG-Dense-Small | -0.03624 [-0.11123, +0.03875] | -0.02557 [-0.19707, +0.14592] | -0.02033 [-0.11033, +0.06966] | +0.01590 [-0.04052, +0.07233] |
| COG-Band minus Native COG HH | +0.23374 [+0.13158, +0.33589] | +0.31956 [+0.17335, +0.46576] | +0.35867 [+0.26055, +0.45679] | +0.12494 [+0.07120, +0.17868] |
| COG-Dense-Small minus Native COG HH | +0.27382 [+0.15013, +0.39752] | +0.39392 [+0.30675, +0.48109] | +0.41679 [+0.33095, +0.50264] | +0.14297 [+0.02579, +0.26014] |
| Transformer A0 minus Native COG HH | -1.77906 [-1.78501, -1.77311] | -1.22624 [-1.32699, -1.12549] | -0.99012 [-1.07423, -0.90601] | +0.78894 [+0.70888, +0.86899] |

### Paired gaps for every seed

| Contrast | Seed | 15 s ΔBPB | 30 s ΔBPB | 60 s ΔBPB | 60−15 s change |
| --- | --- | --- | --- | --- | --- |
| COG-Walsh minus Native COG HH | 17 | +0.225409 | +0.268329 | +0.329583 | +0.104174 |
| COG-Walsh minus Native COG HH | 29 | +0.299623 | +0.447005 | +0.442321 | +0.142698 |
| COG-Walsh minus Native COG HH | 43 | +0.187729 | +0.389710 | +0.417471 | +0.229742 |
| COG-Walsh minus COG-Band | 17 | +0.009034 | -0.009618 | +0.007089 | -0.001944 |
| COG-Walsh minus COG-Band | 29 | +0.018933 | +0.060108 | +0.041509 | +0.022576 |
| COG-Walsh minus COG-Band | 43 | -0.016410 | +0.095883 | +0.064759 | +0.081169 |
| COG-Walsh minus COG-Dense-Small | 17 | -0.069303 | -0.105263 | -0.059588 | +0.009715 |
| COG-Walsh minus COG-Dense-Small | 29 | -0.010148 | +0.012563 | -0.013220 | -0.003072 |
| COG-Walsh minus COG-Dense-Small | 43 | -0.029260 | +0.015983 | +0.011811 | +0.041071 |
| COG-Band minus Native COG HH | 17 | +0.216375 | +0.277947 | +0.322494 | +0.106118 |
| COG-Band minus Native COG HH | 29 | +0.280691 | +0.386897 | +0.400813 | +0.120122 |
| COG-Band minus Native COG HH | 43 | +0.204139 | +0.293828 | +0.352711 | +0.148573 |
| COG-Dense-Small minus Native COG HH | 17 | +0.294712 | +0.373592 | +0.389171 | +0.094459 |
| COG-Dense-Small minus Native COG HH | 29 | +0.309772 | +0.434441 | +0.455542 | +0.145770 |
| COG-Dense-Small minus Native COG HH | 43 | +0.216989 | +0.373727 | +0.405660 | +0.188671 |
| Transformer A0 minus Native COG HH | 17 | -1.779185 | -1.263908 | -1.019256 | +0.759928 |
| Transformer A0 minus Native COG HH | 29 | -1.781390 | -1.231502 | -0.998130 | +0.783260 |
| Transformer A0 minus Native COG HH | 43 | -1.776602 | -1.183307 | -0.952975 | +0.823626 |

## Predeclared time-to-quality observations

These are first-observed endpoint brackets, with right-censoring when no endpoint qualifies. Loss may cross and regress between observations; the bracket does not establish the first continuous-time crossing, and right-censoring does not exclude an earlier unobserved excursion. No interpolation is used.

| Arm | Seed | 3.0 BPB threshold | 2.8 BPB threshold |
| --- | --- | --- | --- |
| Native COG HH | 17 | Right-censored at 60.163 s | Right-censored at 60.163 s |
| Native COG HH | 29 | Right-censored at 60.043 s | Right-censored at 60.043 s |
| Native COG HH | 43 | Right-censored at 60.151 s | Right-censored at 60.151 s |
| COG-Walsh | 17 | Right-censored at 60.107 s | Right-censored at 60.107 s |
| COG-Walsh | 29 | Right-censored at 60.039 s | Right-censored at 60.039 s |
| COG-Walsh | 43 | Right-censored at 60.081 s | Right-censored at 60.081 s |
| COG-Band | 17 | Right-censored at 60.089 s | Right-censored at 60.089 s |
| COG-Band | 29 | Right-censored at 60.078 s | Right-censored at 60.078 s |
| COG-Band | 43 | Right-censored at 60.063 s | Right-censored at 60.063 s |
| COG-Dense-Small | 17 | Right-censored at 60.116 s | Right-censored at 60.116 s |
| COG-Dense-Small | 29 | Right-censored at 60.135 s | Right-censored at 60.135 s |
| COG-Dense-Small | 43 | Right-censored at 60.058 s | Right-censored at 60.058 s |
| Transformer A0 | 17 | 0.000–15.002 s; first observed at 15.002 s | 0.000–15.002 s; first observed at 15.002 s |
| Transformer A0 | 29 | 0.000–15.012 s; first observed at 15.012 s | 0.000–15.012 s; first observed at 15.012 s |
| Transformer A0 | 43 | 0.000–15.012 s; first observed at 15.012 s | 0.000–15.012 s; first observed at 15.012 s |

## Provenance and checks

The analyzer requires every fit, validates configuration/clock/overshoot and available run/corpus identities, regenerates the paired sampling streams, and checks every recorded prefix digest. Actual sample arrays are also checked when supplied. Receipt and sample consistency are distinct from independent checkpoint inference replay.

```json
{
  "input": {
    "input_kind": "raw_json",
    "filename": "gpu_equal_time.json",
    "sha256": "aad46aa9a1c6fba06e74f7b4e560c9b9e496a0def4fa44bab1263fed7c920699"
  },
  "provenance_checks": {
    "sources_checked": true,
    "environment_checked": true,
    "identity_checked": true
  },
  "corpus_manifest_identity_checked": true,
  "sample_verification_methods": [
    "regenerated_stream_checked_against_all_recorded_observation_hashes"
  ],
  "sources": {
    "model_commit": "b5bd460557a90f577e7da2d42071e74a27303d14",
    "model_manifest_sha256": "7a1d6d3cd68106262997468f7ba7aa93f79f6731d60aaa8da5adc74b446b5a54",
    "protocol_sha256": "7e6d2e3f7e73c097a29c6d7d18f3470313c489c11e1692d4d0706518b1b1e676",
    "frozen_training_dependencies": {
      "research/cog-mirage-walsh-002/train.py": "e57dedd13bca6a19b96417ed558e50757c55d71173fcae188e573e9e8ab05c1a",
      "research/cog-mirage-walsh-002/data.py": "21242031271d6ef8aac233d754c905e8157b8bf65138bfe9759ccc7b43a7dee0",
      "research/cog-mirage-walsh-002/models.py": "64de1f7f81f217d0b1b8199bd0098e28a0a988b904f4eecb829783fef2995393",
      "research/cog-mirage-walsh-002/test_models.py": "6d2f3c8a8e6d4a4f085d92fda053fba044a072f2d57588dab39e7a99bb4d56be",
      "research/cog-mirage-walsh-002/test_training.py": "811c38e9dc5efe46ed4f508262dba828be754bc0aa8d8a3f655dacb2016826c6",
      "research/cog-geo-fusion/cog_geo_fusion_002/model.py": "eaf5ae7973957bc68330fe754a8aa6cdb1199189413fee6995aa749f809e75c8",
      "research/cog-geo-fusion/cog_geo_fusion_002/fusion.py": "75cba6712f7535db0c932c454693f7e3350162d9393f765c203961b6eaf73a6c"
    },
    "equal_compute_sha256": "2eee44f09aee9d41cd90d728ed6b315f85f26ba8f090c1cd96183c373e108345"
  },
  "environment": {
    "torch": "2.11.0+cu130",
    "numpy": "2.4.6",
    "python": "3.13.11",
    "platform": "Linux-4.19.0-gvisor-x86_64-with-glibc2.41",
    "cuda_runtime": "13.0",
    "cudnn": 91900,
    "device": "cuda",
    "precision": "fp32",
    "tf32": false,
    "default_dtype": "torch.float32",
    "autocast_enabled": false,
    "deterministic_algorithms": true,
    "threads": 2,
    "gpu": {
      "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
      "capability": [
        12,
        0
      ],
      "total_memory_bytes": 101975851008,
      "index": 0,
      "uuid": "efbf8837-2e39-8b97-147b-8eed141ab6ef"
    },
    "nvidia_driver_inventory": "0, GPU-efbf8837-2e39-8b97-147b-8eed141ab6ef, 595.71.05, NVIDIA RTX PRO 6000 Blackwell Server Edition"
  },
  "dataset": {
    "dataset": "Salesforce/wikitext",
    "config": "wikitext-103-raw-v1",
    "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "encoding": "UTF-8 row + newline; continuous split stream",
    "evidence_kind": "real_text",
    "splits": {
      "train": {
        "bytes": 541096899,
        "sha256": "41804ed6e092c369f049a4a29114eea709e848b076cbb716d7a14e6945c336c1"
      },
      "validation": {
        "bytes": 1148008,
        "sha256": "a42356f6a8ff1d25daf25ec9db49e10a537c265581b61c74604bb63231dee719"
      }
    }
  }
}
```

## Scope of the evidence

This finite pilot measures development loss and exposure under one implementation and training recipe. It does not establish intelligence retention, a general architecture ranking, optimized-kernel potential or asymptotic learning behavior. Training warmup, evaluation, checkpointing, export and other lifecycle costs are separate from the plotted training clock and remain in the raw receipts.
