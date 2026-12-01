# Frozen calibrated robust estimator: independent scale audit
Reused the exact ADM-009 supplemental.py robust estimator (see local results branch) and its previously calibrated prior and hyperparameters, without adjusting to seeds 1001–1003. Prior mean [0.8291194591460724,0.0800285387738369,0.02134022330567912,0.02095338042671599,0.13003965690995964]; prior sd [0.06329219784816859,0.023222839455556536,0.0094189104864438,0.010866944085772384,0.03456113837982397]. Regularization .001, decay 1.0, Huber threshold .015; prior dev objective .0024438181426376104. Supplied physical feature basis. Actual evaluation on 3*256 IID and 3*256 OOD worlds, same paired samples as the independent remote scale neural fits. No train or dev changes. Report NRMSE:
| Panel | Seed | 24 | 128 | Switch24 | Stationary24 |
|---|---:|---:|---:|---:|---:|
| IID |1001|.238601908|.305496007|.337025255|.085718907|
| IID |1002|.265520751|.315683931|.352614850|.101730369|
| IID |1003|.246622458|.296954334|.346342117|.103199363|
| OOD |1001|.259306699|.307706863|.337771654|.116960667|
| OOD |1002|.242715552|.315363973|.336493582|.111642666|
| OOD |1003|.248692155|.300505579|.328878522|.115604870|
| IID mean |-|.250248373|.306044757|.345327407|.096882880|
| OOD mean |-|.250238135|.307858805|.334381253|.114736068|
Zero divergence on all panels. This calibrated prior control is substantially stronger than uncalibrated Huber in the archived study; it beats all neural models on stationary 24-step cases, and U384 lowers switched-law error by 36.8% relative to it. GQA128 is slightly better still. This is not evidence against a stronger change-point-aware statistical estimator: decay 1.0 carries past observations equally; explicit change-point inference is the next control. Source/evidence: original supplemental.py plus original prior parameters, data generator experiment.py pinned by PR #150, current results.