# Repeated evidence without hidden-state reset

Percentages are medians over ten seeds. Joint flip requires correctness immediately before the flip and throughout the final eight steps of the 44-step response window. Complete covers all slots, waiting periods and warmup steps 57–64.

|Arm|Length|Step|Stable switch|Joint flip|Hold|Complete|Endpoint|Joint mean ± SD|
|---|---|---|---|---|---|---|---|---|
|delayed56|12|1024|96.50|95.73|97.91|71.97|97.95|86.24 ± 21.59|
|delayed56|12|4096|95.41|93.95|96.40|43.75|97.27|84.65 ± 23.83|
|delayed56|24|1024|92.67|92.39|96.37|47.07|96.09|78.50 ± 28.38|
|delayed56|24|4096|92.41|89.91|92.83|5.37|94.43|76.09 ± 29.82|
|randomized_time_only|12|1024|83.57|80.04|83.75|42.77|84.38|69.40 ± 29.56|
|randomized_time_only|12|4096|83.58|79.69|83.85|16.60|86.62|68.25 ± 29.64|
|randomized_time_only|24|1024|67.29|61.76|71.50|12.89|71.97|56.16 ± 33.24|
|randomized_time_only|24|4096|64.50|57.92|68.78|0.10|71.39|53.92 ± 33.63|
|soft56|12|1024|99.89|99.80|99.79|97.46|100.00|98.56 ± 2.01|
|soft56|12|4096|99.90|99.86|99.83|94.43|100.00|98.47 ± 2.16|
|soft56|24|1024|90.39|90.11|99.16|41.31|99.80|88.52 ± 7.14|
|soft56|24|4096|91.19|90.96|99.49|5.18|99.71|89.20 ± 6.85|
|soft56_uncapped|12|1024|86.66|84.56|91.43|46.88|83.89|77.92 ± 23.16|
|soft56_uncapped|12|4096|76.33|71.97|80.29|17.19|74.12|67.68 ± 29.87|

- n=12. M1 True, M2 True (median change -0.00 pp, last window 99.85%), M3 True.
- M4 vs delayed56, n=12. Wins 7, ties 0, losses 3. Median paired gain +5.51 pp.
- M4 vs randomized_time_only, n=12. Wins 10, ties 0, losses 0. Median paired gain +17.61 pp.
- n=24. M1 True, M2 True (median change +0.78 pp, last window 91.31%), M3 False.
- M4 vs delayed56, n=24. Wins 6, ties 0, losses 4. Median paired gain +6.92 pp.
- M4 vs randomized_time_only, n=24. Wins 8, ties 0, losses 2. Median paired gain +32.48 pp.
