# Selective persistence | Phase A

One row per seed at n=24. Rates are fractions. Latency 65 means censored. The paired column requires old whole-sequence correctness at 32 and fresh new correctness at 96.

|Model|Seed|Halt|S1 decay|S2 switch|Latency|Paired|S3 pulse 1 / 2|S4 damage|A1 plateau|A4 raw / centered|
|---|---|---|---|---|---|---|---|---|---|---|
|jepa_fp_noisy|42|False|-0.016|0.000|65|0/472|0.000 / 0.000|0.001|False|1.606 / 1.616|
|jepa_fp_noisy|123|False|-0.088|0.008|65|0/278|0.008 / 0.008|0.022|False|2.798 / 2.795|
|jepa_fp_noisy|777|False|0.156|0.012|65|2/414|0.008 / 0.008|0.002|False|1.578 / 1.547|
|lenz_radial|42|False|0.395|0.006|65|0/6|0.004 / 0.004|0.128|False|2.183 / 2.183|
|lenz_radial|123|False|0.408|0.002|65|0/27|0.002 / 0.002|0.081|False|2.861 / 2.853|
|lenz_radial|777|False|0.020|0.059|65|0/137|0.059 / 0.059|0.000|False|1.219 / 1.206|
|baseline|42|False|0.117|0.025|65|0/36|0.025 / 0.025|0.036|False|2.508 / 2.490|
|baseline|123|False|0.021|0.004|65|0/166|0.004 / 0.004|0.044|False|1.724 / 1.733|
|baseline|777|False|0.445|0.010|65|0/0|0.008 / 0.008|0.284|False|1.824 / 1.836|
|jepa_fp_noisy|42|True|-0.025|0.004|65|0/459|0.004 / 0.004|0.000|False|1.405 / 1.399|
|jepa_fp_noisy|123|True|-0.076|0.016|65|0/281|0.016 / 0.016|0.000|False|1.155 / 1.143|
|jepa_fp_noisy|777|True|0.002|0.008|65|0/456|0.008 / 0.008|0.000|False|1.273 / 1.285|
|baseline|42|True|0.027|0.035|65|0/66|0.037 / 0.037|0.000|False|1.000 / 1.000|
|baseline|123|True|-0.002|0.008|65|0/231|0.008 / 0.008|0.000|False|1.000 / 1.000|
|baseline|777|True|0.043|0.025|65|0/96|0.025 / 0.025|0.002|False|1.463 / 1.455|

Phase B functional gate = True. Raw noisy JEPA paired switches = 2/1164.

See results_selective_a.json for n=32, recovery curves, pulse durations and reverse trials. Undefined reverse thresholds do not establish hysteresis. Matched-noise equivalence is untested. A4 estimates are local lower bounds. See SELECTIVE_PROTOCOL.md for the shift symmetry limitation.
