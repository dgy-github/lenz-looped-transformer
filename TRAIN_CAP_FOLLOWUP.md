# Training-time cap follow-up

This secondary comparison leaves the frozen inference-only C1–C7 adjudication unchanged.
Both policies use R=56 at inference. Only the second uses the projection during training.
Training schedules and seed IDs match. Results below use 512 inputs per seed at step 512,
then 44 additional steps. Joint success requires a correct old answer, a correct no-flip
endpoint and a stable changed answer on the same example.

| Length | Cap applied | Old correct median | Hold median | Switch median | Joint median | Joint mean ± population SD |
|---|---|---:|---:|---:|---:|---:|
|12|Inference|92.68%|92.29%|79.49%|77.05%|68.65 ± 29.79%|
|12|Training and inference|7.81%|7.81%|7.13%|2.64%|28.69 ± 36.72%|
|24|Inference|85.16%|83.79%|68.36%|66.99%|56.70 ± 32.29%|
|24|Training and inference|0.59%|0.59%|0.78%|0.29%|25.33 ± 35.90%|

Training with the cap won 3/10 paired comparisons at length 12 and 4/10 at length 24.
The variance across seeds increased. At length 12, seeds 5, 13 and 42 had zero
correct sequences even before the flip under training-time projection. Seed 1 improved
from 17 to 410 joint successes. These outcomes do not isolate optimization failure
from drift during long inference. Inspect early accuracy before attributing a mechanism.

Sources: [per-seed data](CONTINUOUS_RESULTS.csv), [summary](CONTINUOUS_RESULTS.md),
[training](continuous_train.py). This comparison uses existing outputs without retraining.
