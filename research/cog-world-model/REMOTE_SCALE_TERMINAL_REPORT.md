# ADM-009 independent scale campaign: terminal results (ADM-010 parent)
Run 46457005447, head 0cb195bbbe6c4f353476513643a67c54fa1bae6e, PR #150. All 18 jobs successful; 18/18 artifact ZIPs independently downloaded and outer SHA256 matched GitHub digests. 126/126 internal manifest entries verified. Total 1,098,985,868 bytes. Artifacts expire 2027-02-28 unless separately retained. Original prior archives' binary remote transfer remains incomplete. Preserve links and digests; not equivalent to permanent binary Git custody.
Three fresh seeds, no warm basis, 2400 updates each, 691200 training world presentations and 16,588,800 scalar query/rollout targets, matched examples within seed. 256 fresh IID and 256 OOD worlds per seed per fit. Mean neural NRMSE:
| Model | Parameters | IID24 | IID128 | OOD24 | OOD128 | IID switch24 | IID stationary24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| U128 | 1059470 | .205578 | .255677 | .214424 | .269032 | .232145 | .175813 |
| U384 | 9346830 | .191868 | .239026 | .202021 | .255204 | .218162 | .161103 |
| GQA128 | 1016222 | .187016 | .229720 | .198439 | .246943 | .212993 | .158465 |
| GQA384 | 9588974 | .199573 | .245515 | .208368 | .262661 | .227903 | .168253 |
| GRU128 | 1181978 | .363885 | .484422 | .376966 | .505364 | .391017 | .333760 |
| GRU384 | 10757998 | .283410 | .370995 | .308335 | .409067 | .300817 | .264835 |
All terminal neural predictions: zero divergence on IID/OOD 128. Width helps U at final exposure but does not establish superiority; U384 beats GQA384 in 1/3 seeds on IID128, GQA128 is strongest mean; two of three GRU128 seeds have high error. U384 and GQA384 development 24-step error continues falling at 2400; neither demonstrated convergence. Approximate runner times cannot support controlled speed ranking.
Mean dev24 at steps [1,50,100,200,400,600,1000,1600,2400]:
U128 [1.390909,.721382,.394395,.320692,.270628,.188514,.188120,.175241,.183626]
U384 [1.392138,.880151,.521999,.346021,.242289,.211193,.195927,.169925,.162069]
GQA128 [1.391064,.843316,.406012,.279049,.219106,.196975,.191111,.172322,.168085]
GQA384 [1.392230,.877882,.560686,.392956,.256824,.236050,.207429,.224343,.179002]
GRU128 [1.390983,.722291,.730269,.659343,.471254,.442423,.419900,.395637,.391760]
GRU384 [1.391881,.743958,.678846,.614240,.441742,.465773,.327858,.276054,.292901]
Partial independent local evaluation replay: 15/18 completed before runtime timeout; 13 match within 1e-6 for all recorded numerical metrics, including six U. Two GQA384 all-metric maxima .000222803 and .007151604; further metric-specific audit required. Three GRU384 still to replay. These are archived terminal metrics, not an assertion of exact independent replication of all 18. No scale/promotion claim. Child PR #151 resumes all exact parents through 7200 updates, adds six cosine LR comparison arms. The strong calibrated robust estimator from the local campaign must be evaluated afresh; ordinary Huber with a fixed window in the remote campaign is not a sufficient final analytic comparator.
