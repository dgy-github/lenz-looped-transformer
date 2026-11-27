# Pre-registration: v3 Prefix-XOR experiment

Written **before** any Lenz / step_decay / train_long / active_gate run on this task,
and before the test split was touched. Only one baseline pilot on the *validation*
split has been run (to confirm the task is learnable and that latent reversals occur).

## Pilot facts (baseline, seed 0, validation split, 3000 steps)
- n=12 (train length): seq acc 94.7% @T=12, 92.4% @T=96 -> task is learned.
- n=24 / 32 (length extrapolation): seq acc 15.0% / 3.9% @T=n -> large headroom.
- Latent velocity reversal (cos(v_t, v_{t-1}) < 0) during reasoning (T <= n): 11–13% of steps.
  After T > n: ~0% (pure drift, norm grows 60 -> 1172).

## Protocol
- Methods: baseline, active_gate, train_long (T in [12,40]), step_decay, lenz_radial, lenz_full.
- Tuning: each method with a hyperparameter gets exactly 3 values, trained with seed 0 and
  selected on the validation split.
  - step_decay T0 in {8, 16, 32}
  - lenz_radial / lenz_full R in {40, 80, 160}
- Test: 3 seeds (42, 123, 777), test split touched once.
- Primary metric (`score`): mean sequence accuracy over n in {12, 24, 32},
  each averaged over T in [n, 96].

## Success criteria (decided in advance)
- **C1 (Lenz helps at all):** best Lenz variant beats the best non-Lenz method on test `score`
  by more than 2x the larger of the two seed standard deviations.
- **C2 (AC / magnetic part matters):** lenz_full beats lenz_radial on test `score` by more than
  2x the larger seed std.
- **C3 (descriptive):** fraction of steps where rho > 0.01 in lenz_full during reasoning (T <= n).

Interpretation:
- C1 fails -> theory not supported on this task either.
- C1 passes, C2 fails -> only radial containment is supported; the eddy / magnetic-steering part is not.
- C1 and C2 pass -> the full Lenz mechanism is supported on this task.
