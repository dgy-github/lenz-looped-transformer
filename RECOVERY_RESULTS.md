# Recovery after missed switches at n=24

Ten verified replays, 512 streams per seed. Counts are per seed. CSV rates are fractions.
A miss requires a correct pre-state and an error at +37 through +44.
Recovery requires eight consecutive correct steps after an incorrect +44 before the next flip or end.
Latency counts steps after +44. Relapse is conditional on recovery. Maintained uses all eligible cases.
Within16 requires 16 available steps. Next target uses eligible unresolved cases with a subsequent flip.
First failures are classified by the first scored error. Wait includes gaps after scoring windows.

|Metric|Median|Min|Max|Defined seeds|
|---|---:|---:|---:|---:|
|misses|1449|177|4563|10|
|correct44|1286.5|154|3242|10|
|wrong44|145|21|1321|10|
|eligible|138|20|1249|10|
|recovered|120|0|1155|10|
|relapses|0.5|0|26|10|
|fixed16|120|17|1069|10|
|fast16|90.5|0|928|10|
|followed|10.5|0|306|10|
|next_ok|6|0|142|10|
|latency|9|8|11|9|
|warmup|0|0|0|10|
|flip|446|152|507|10|
|hold|6.5|0|71|10|
|wait|3|0|101|10|
|complete|26.5|0|352|10|
|any_miss_pct|92.58%|29.69%|100.00%|10|
|repeated_pct|74.41%|4.30%|100.00%|10|
|correct44_pct|87.75%|70.80%|97.95%|10|
|coverage_pct|94.96%|91.36%|100.00%|10|
|recovery_pct|93.07%|0.00%|100.00%|10|
|relapse_pct|0.09%|0.00%|9.94%|9|
|maintained_pct|92.12%|0.00%|100.00%|10|
|within16_pct|84.67%|0.00%|100.00%|10|
|next_target_pct|82.42%|0.00%|100.00%|9|
