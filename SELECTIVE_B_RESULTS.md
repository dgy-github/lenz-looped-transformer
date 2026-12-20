# Migration curriculum on prefix XOR

Three training seeds, 512 inputs per length. Negative decay means improvement. Latency 65 indicates failure to reach eight consecutive correct steps by the horizon. Paired counts condition on a correct old sequence at 32 and a correct fresh new sequence at 96.

All new arms have eight extra steps per batch. The reference is the published four-step hold model. Its compute budget is smaller. For the training pulse d=8, the final anchor is still flipped. Only d=4 reverts before the migration loss.

## Length 24

|Model|Seed|Halt|Hold32|Decay|Switch|Latency|Paired|Pulse 1 / 2|Damage|
|---|---|---|---|---|---|---|---|---|---|
|jepa_fp_noisy|42|False|0.947|-0.016|0.000|65|0/472|0.000 / 0.000|0.001|
|jepa_fp_noisy|123|False|0.707|-0.088|0.008|65|0/278|0.008 / 0.008|0.022|
|jepa_fp_noisy|777|False|0.953|0.156|0.012|65|2/414|0.008 / 0.008|0.002|
|jepa_fp_noisy|42|True|0.924|-0.025|0.004|65|0/459|0.004 / 0.004|0.000|
|jepa_fp_noisy|123|True|0.656|-0.076|0.016|65|0/281|0.016 / 0.016|0.000|
|jepa_fp_noisy|777|True|0.926|0.002|0.008|65|0/456|0.008 / 0.008|0.000|
|hold_plus_migration|42|False|0.023|0.018|0.016|65|0/0|0.008 / 0.008|0.432|
|hold_plus_migration|42|True|0.021|0.016|0.020|65|0/0|0.010 / 0.010|0.067|
|migration_only|42|False|0.049|-0.518|0.523|33|11/14|0.000 / 0.000|0.085|
|migration_only|42|True|0.051|-0.285|0.336|65|8/11|0.004 / 0.004|0.005|
|ce_migration|42|False|0.012|0.008|0.002|65|0/0|0.002 / 0.002|0.282|
|ce_migration|42|True|0.012|0.008|0.002|65|0/0|0.002 / 0.002|0.188|
|hold_plus_migration|123|False|0.006|0.002|0.004|65|0/0|0.008 / 0.008|0.317|
|hold_plus_migration|123|True|0.006|0.004|0.006|65|0/0|0.008 / 0.008|0.085|
|migration_only|123|False|0.092|-0.420|0.541|29|16/19|0.021 / 0.018|0.145|
|migration_only|123|True|0.088|-0.020|0.191|65|1/1|0.012 / 0.014|0.006|
|ce_migration|123|False|0.059|-0.031|0.059|65|2/4|0.006 / 0.006|0.174|
|ce_migration|123|True|0.039|0.029|0.010|65|0/0|0.012 / 0.014|0.205|
|hold_plus_migration|777|False|0.008|-0.002|0.002|65|0/0|0.010 / 0.008|0.343|
|hold_plus_migration|777|True|0.008|-0.006|0.000|65|0/0|0.006 / 0.006|0.063|
|migration_only|777|False|0.020|-0.152|0.145|25|0/0|0.045 / 0.047|0.336|
|migration_only|777|True|0.020|-0.537|0.438|65|0/2|0.006 / 0.008|0.003|
|ce_migration|777|False|0.000|-0.002|0.004|65|0/0|0.004 / 0.004|0.213|
|ce_migration|777|True|0.000|-0.002|0.004|65|0/0|0.004 / 0.004|0.117|

## Length 32

|Model|Seed|Halt|Hold32|Decay|Switch|Latency|Paired|Pulse 1 / 2|Damage|
|---|---|---|---|---|---|---|---|---|---|
|jepa_fp_noisy|42|False|0.312|-0.574|0.002|65|0/122|0.002 / 0.002|0.002|
|jepa_fp_noisy|123|False|0.197|-0.451|0.008|65|0/54|0.012 / 0.012|0.023|
|jepa_fp_noisy|777|False|0.248|-0.418|0.008|65|0/84|0.006 / 0.006|0.007|
|jepa_fp_noisy|42|True|0.322|-0.457|0.018|65|0/104|0.018 / 0.018|0.000|
|jepa_fp_noisy|123|True|0.201|-0.150|0.059|65|0/64|0.059 / 0.059|0.002|
|jepa_fp_noisy|777|True|0.268|-0.361|0.021|65|0/90|0.020 / 0.020|0.001|
|hold_plus_migration|42|False|0.004|-0.002|0.002|65|0/0|0.002 / 0.002|0.431|
|hold_plus_migration|42|True|0.004|0.000|0.002|65|0/0|0.002 / 0.002|0.114|
|migration_only|42|False|0.010|-0.324|0.330|65|1/1|0.000 / 0.000|0.069|
|migration_only|42|True|0.010|-0.068|0.066|65|0/0|0.000 / 0.000|0.016|
|ce_migration|42|False|0.010|0.006|0.002|65|0/0|0.002 / 0.002|0.270|
|ce_migration|42|True|0.010|0.006|0.002|65|0/0|0.002 / 0.002|0.209|
|hold_plus_migration|123|False|0.006|0.000|0.002|65|0/0|0.004 / 0.004|0.351|
|hold_plus_migration|123|True|0.008|0.006|0.002|65|0/0|0.004 / 0.004|0.135|
|migration_only|123|False|0.023|-0.158|0.246|65|0/0|0.006 / 0.006|0.145|
|migration_only|123|True|0.023|-0.006|0.055|65|0/0|0.016 / 0.018|0.015|
|ce_migration|123|False|0.021|0.014|0.012|65|0/0|0.002 / 0.002|0.194|
|ce_migration|123|True|0.021|0.018|0.006|65|0/0|0.004 / 0.004|0.246|
|hold_plus_migration|777|False|0.002|-0.006|0.000|65|0/0|0.010 / 0.010|0.348|
|hold_plus_migration|777|True|0.002|-0.004|0.000|65|0/0|0.010 / 0.010|0.095|
|migration_only|777|False|0.004|-0.254|0.244|65|0/0|0.012 / 0.014|0.344|
|migration_only|777|True|0.004|-0.225|0.182|65|0/0|0.016 / 0.016|0.010|
|ce_migration|777|False|0.002|0.000|0.004|65|0/0|0.004 / 0.004|0.198|
|ce_migration|777|True|0.002|0.000|0.004|65|0/0|0.004 / 0.004|0.120|

## Raw n=24 comparison

- jepa_fp_noisy switch 0.0065 ± 0.0049, decay 0.0176
- hold_plus_migration switch 0.0072 ± 0.0060, decay 0.0059
- migration_only switch 0.4030 ± 0.1829, decay -0.3633
- ce_migration switch 0.0215 ± 0.0263, decay -0.0085

S6 switch gain 0.0007 against threshold 0.0121. Additional decay -0.0117. Switch difference vs CE -0.0143.

No ten-seed confirmation. Interpret high switch scores alongside hold accuracy and paired coverage.
