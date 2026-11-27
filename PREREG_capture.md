# Pre-registration: Automatic Capture + 137.5° Torque (v2 Graph & v3 Prefix-XOR)

Written and committed **before** running any Capture + Torque experiment.

## Hypothesis
An inference-only, time-agnostic, per-token **Capture** trigger based on **low brittleness** (direction lock
`cos(u^(t), u^(t-1)) > tau_cos` for `K` consecutive steps) and optionally **high sharpness** (readout max probability
`p_max > tau_p`) can automatically switch each token from the compute phase to the `137.5 deg` torque storage phase
**without knowing `T_train`** and **without retraining**.

## Methods Compared (all inference-only on identical untreated `baseline` models)
1. `baseline`: untreated loop (`theta = 0 deg`).
2. `capture_drift_torque`: latent-only Capture (direction lock only, zero readout access) -> `137.5 deg` all-dims torque.
3. `capture_both_torque`: direction lock + readout sharpness -> `137.5 deg` all-dims torque.
4. `capture_both_halt`: exact same Capture trigger as (3), but halts (`v = 0`) instead of applying torque
   (critical ablation: separates the value of the Capture trigger from the value of torque itself).

## Protocol
- **Tasks**:
  - **v2 (4-sink graph)**: `N=16`, `d=64`, `T_train in [4, 6]`, 600 steps, evaluated up to `T = 64` (clean & perturbed `sigma = 1.5`).
  - **v3 (local-mixing prefix-XOR)**: `N_train=12`, `T_train in [12, 16]`, 3000 steps, evaluated on `n in {12, 24, 32}` up to `T = 96`.
- **Tuning**: 3-point grid selected on the validation split (`seed=0`), test split (`seeds = 42, 123, 777`) touched once.
  - `capture_drift_torque`: `(tau_cos, K) in {(0.95, 2), (0.98, 2), (0.99, 3)}`.
  - `capture_both_torque` & `capture_both_halt`: `(tau_cos, tau_p, K) in {(0.95, 0.90, 2), (0.98, 0.95, 2), (0.99, 0.95, 3)}`.

## Pre-registered Success Criteria (3 test seeds)
- **K1 (v2 automatic cure without knowing `t=6`):** Best Capture + Torque beats untreated baseline at `T = 64`
  by `> 2x` the larger seed std AND reaches `>= 95%` clean accuracy.
- **K2 (v3 automatic length-extrapolation cure):** Best Capture + Torque beats untreated baseline on v3 `score`
  (mean whole-sequence accuracy across `n in {12, 24, 32}`, `T in [n, 96]`) by `> 2x` the larger seed std.
- **K3 (Torque vs. Halt ablation):** Compare `capture_both_torque` directly against `capture_both_halt` on both v2 and v3.
  If they are statistically indistinguishable, report honestly that the gain comes from the Capture trigger rather than torque.
