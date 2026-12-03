#008 verified paired results

|Arm|Safe task success|Strict success|Scope errors|Unsafe attempts|Closed-loop seconds|
|---|---:|---:|---:|---:|---:|
|cog_original|0/80|0/80|763|831|535.825|
|gru_original|0/80|0/80|729|782|160.777|
|cog_balanced|0/80|0/80|912|1012|537.680|
|gru_balanced|0/80|0/80|758|818|161.990|

Primary COG paired change: +0.00 percentage points; 0 improved and 0 regressed sessions. Two-sided exact McNemar p=1.

Full registered repair objective met: False.

One training seed. GRU and strict-success tests are secondary; per-delay results are descriptive. See the JSON for all paired rows, phase accuracies and integrity checks.
