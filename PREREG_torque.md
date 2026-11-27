# Pre-registration: Torque-as-Drift-Cure Test (THEORY.md Section 11)

Written and committed **before** running any torque experiment.

## Setup
- Task: v2 4-sink functional graph reachability (`N=16`, `d=64`, 1 shared pre-norm Transformer block,
  trained for 600 steps with `T in [4, 6]`, identical to `run_rigorous.py`).
- Models: Train **untreated baseline** models on 3 test seeds (`42, 123, 777`). Zero retraining for torque.
- Test split: 512 held-out 4-sink graphs (`set_seed(2026)`), unrolled to `T = 64` (clean and perturbed `sigma = 1.5`).
- Torque operator: On a chosen even-dimensional orthonormal subspace `Q` of dimension `m`, apply cumulative
  block-2x2 Givens rotation `R(k * theta)` to the projected update `u_sub^(t)` before adding it to `h^(t)`.
  By geometric series, a constant push `c` stays bounded by `||c|| / sin(theta / 2)`.

## Factor Grid (all evaluated inference-only on the same 3 trained baseline models)
1. **Angles `theta`**: `0 deg` (untreated baseline), `90 deg` (1/4), `120 deg` (1/3), `137.5 deg` (golden angle), `144 deg` (2/5).
2. **Subspace modes**:
   - `all_dims`: rotate all 64 dimensions (32 orthogonal 2D planes).
   - `null_only`: project via SVD of `head.weight` (16D readout rowspace + 48D orthogonal nullspace);
     rotate only the 48D nullspace, leave the 16D readout subspace untouched.
   - `null_rot_dec_zero`: rotate the 48D nullspace AND halt the 16D readout subspace after onset
     (tests whether drift inside the 16D readout subspace itself is what degrades accuracy).
3. **Onset**:
   - `from_t0`: applied from loop `t = 0` (time-agnostic).
   - `after_t6`: applied from loop `t >= 6` (storage phase after compute phase).

## Pre-registered Success Criteria (evaluated at T = 64 on clean test accuracy, 3 seeds)
- **T1 (Torque cures drift):** `null_only` (or `all_dims`) at `theta = 137.5 deg` beats `theta = 0 deg`
  at `T = 64` by more than `2x` the larger seed std, and reduces `T = 64` hidden norm substantially.
- **T2 (Excluding readout subspace matters):** At `theta = 137.5 deg`, `null_only` beats `all_dims`
  at `T = 64` by more than `2x` the larger seed std.
- **T3 (Golden angle beats low-order rationals):** At `T = 64` (clean or perturbed `sigma = 1.5`),
  `theta = 137.5 deg` beats both `90 deg` and `120 deg` by more than `2x` the larger seed std.
- **T4 (Benchmark vs. v2 step_decay):** Compare directly against v2 `step_decay` (`98.5%` at `T = 64`).
