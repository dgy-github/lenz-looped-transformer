# Pre-registration: Continuous Scale Control of the Accumulated State

Written **before** running continuous scale-control experiments.
Status: **FROZEN** before controller runs. SHA-256 recorded in companion file.
Builds on `PREREG_randomized_time_only.md`, `LATE_INTERVENTIONS.md`, `LATE128_RESULTS.md`.

## Motivation: what the late-intervention round established

At `n=12`, evidence injected at `T=128` with fixed `Delta=44` post-injection steps,
10 seeds, existing `randomized_time_only` checkpoints, no retraining:

| Intervention | Switch % | Hold % | Joint % |
|---|---|---|---|
| none | 8.85 | 39.53 | 4.08 |
| Lenz full, R=80 | 2.66 | 87.85 | 2.09 |
| Lenz full, R=160 | 6.89 | 48.42 | 3.63 |
| input gain x2 / x4 | 23.42 / 39.28 | 73.18 / 77.29 | 20.00 / 33.01 |
| restore T=32 norm (188.8 -> 55.8) | 69.88 | 74.82 | 60.94 |
| one-time `h *= 0.5` / `h *= 0.25` at injection | 41.66 / 74.88 | 64.32 / 80.92 | 35.06 / 62.19 |

Joint success = same sample originally correct, still correct with unchanged input, and
stably correct after evidence flip. Mean state norm grew `55.8 (T=32) -> 188.8 (T=128)`;
`55.8/188.8 = 0.296`, close to the exploratory optimum `alpha=0.25`.

Mechanistic reading registered in advance of this round:

- The relative-scale ratio `rho_t = ||inj(x)|| / ||h_t||` falls as the residual state
  accumulates, diluting both evidence injection and residual updates. Two opposite
  interventions (amplify input, shrink state) monotonically restore switching, supporting
  the relative-scale hypothesis from both ends.
- Hypothesis: excess norm growth can impair both retention and flexibility. shrinking `h` improves hold and
  switching together. State direction is largely intact; scale is what breaks.
- Lenz update damping acts on the increment `u_t`, further shrinking the numerator when
  `rho` is already too small (R=80: hold 87.85%, switch 2.66% — over-stabilization
  signature). The effective intervention acts on the accumulated state `h` itself.
  Continuous norm capping is Lenz re-aimed: projection of state instead of damping of
  updates.

Caveats carried into this design:

- `alpha=0.25` was an exploratory add-on chosen after seeing the norm-restoration result;
  it requires confirmatory sweep, not single-point reuse.
- Seed variance is large (norm-restoration SD 32.25 points; seed 1 nearly unresponsive).
  Medians and per-seed tables are headline, means secondary.
- Complementarity ("scaling only helps the migration-trained model") is confounded:
  other models' early norms are far larger (JEPA 197.5, CE 725.9, fixed-schedule 87.8 at
  T=32 vs primary 55.8), so restoring *their* early norm may still leave them outside the
  plastic scale regime. An equal-absolute-norm control is required (Arm C below).
- The best one-time scaling was applied at the known injection moment. Automatic,
  injection-agnostic control is unproven — that is the question of this round.

## Hypotheses

- **H7 (continuous control):** A per-step norm cap on `h`, active from the start and blind
  to injection timing, preserves joint success at `T=256` and `T=512` injections near the
  one-time-oracle-scaling level at `T=128`, without retraining.
- **H8 (scale, not timing):** The benefit is a function of achieved state scale, not of
  intervention timing: continuous cap, periodic rescaling, and oracle one-time scaling at
  matched post-intervention norm give comparable joint success.
- **H9 (complementarity, deconfounded):** At equal absolute target norm, scaling restores
  switching only in the migration-trained model, not in JEPA / fixed-schedule / CE models.

## Interventions

All applied at inference on existing checkpoints unless stated. `h` is per-token state;
norms are per-token unless the arm says global.

- **Cap (primary):** after each step,
  `h <- h * min(1, R / ||h||)` per token, `R in {40, 56, 80, 112}` (56 ~ T=32 norm).
  Active from step 0; controller never sees injection time.
- **Cap-late:** same cap switched on at `t=32` (tests whether early unconstrained growth
  matters).
- **Periodic rescale:** `h *= 0.5` every 32 steps, no cap (discrete dissipation control).
- **Exponential decay:** `h <- (1 - lam) h + u_t` form via per-step factor
  `gamma in {0.99, 0.995}` applied to `h` before update (smooth alternative).
- **Global-norm cap:** cap on Frobenius norm over tokens, matched RMS upper bound per token to
  `R=56` arm (isolates per-token vs global geometry).
- **Oracle one-time scaling (reference):** `h *= alpha` at injection,
  `alpha in {0.125, 0.25, 0.375, 0.5}` confirmatory sweep.
- **Input gain (reference):** gain `{2, 4, 8}` from injection, no state intervention.
- **Train-time cap (secondary):** retrain `randomized_time_only` with cap `R=56` active
  during training and evaluation, 10 seeds — tests whether the model learns a better
  operating point when scale is controlled throughout. Reported separately; H7 is judged
  on inference-only arms.

## Arms and controls

- **Arm A (primary):** `randomized_time_only`, 10 seeds, all interventions above.
- **Arm B:** `fixed_schedule_migration`, `jepa_fp_noisy`, `ce_randomized_time_only`,
  10 seeds each, cap `R in {56, 80}` and oracle `alpha=0.25`.
- **Arm C (equal-absolute-norm control, H9):** all four model families scaled at injection
  to the same absolute per-token norm target `56` (whatever alpha that requires), plus
  cap `R=56` from step 0.

## Evaluation protocol

- `n=12` primary; `n=24` secondary. 512 sequences per cell, `set_seed(2026)`.
- Injection times `T_inject in {128, 256, 512}`, fixed post-injection budget `Delta=44`.
  Controller arms are injection-blind; oracle arms are labeled oracle in every table.
- Metrics: joint success (headline), strict switch rate, hold rate, excess latency
  (raw minus propagation minimum `d_min`), per-token norm trajectory (mean, p90) logged
  every 16 steps, upstream collateral damage.
- Pulse selectivity (`d in {1,2,4,8,permanent}`) at `T_inject=256` for the best cap arm,
  best defined in advance as highest joint success at `T=128` (ties: larger `R`).
- Statistics: per-seed tables, median + IQR headline, mean ± SD secondary; seed 1-type
  non-responders are reported, never dropped; paired joint-success win counts vs raw.

## Pre-registered criteria

- **C1 (Long-run joint success, H7):** cap arm (some `R` in the registered grid) joint
  success median `>= 50%` at `T_inject=256` and `>= 40%` at `512`, vs raw expected `< 10%`.
- **C2 (No oracle needed):** best cap joint success at `T=128` within 15 points of oracle
  `alpha=0.25` joint success (median across seeds).
- **C3 (Hold not sacrificed):** cap hold rate at `T=512` window `>=` raw hold rate, and
  `>= 60%` absolute.
- **C4 (Scale-not-timing, H8):** at matched achieved norm, cap / periodic / oracle joint
  success pairwise within 15 points (medians) at `T=128`.
- **C5 (Complementarity, H9):** Arm C equal-norm scaling joint success `>= 40%` median for
  primary model and `< 15%` for each other family. If other families also recover, H9 is
  rejected and the claim becomes "scale control alone restores switching" — a stronger,
  simpler result, reported as such.
- **C6 (Alpha confirmation):** oracle sweep shows an interior optimum or plateau
  (joint success at `alpha=0.25` within 10 points of sweep maximum), confirming 0.25 was
  not a lucky point.
- **C7 (Selectivity preserved):** best cap arm pulse `d<=2` false-switch `<= 10%` at
  `T_inject=256`, monotone in `d`.

## Diagnostics on the best cap model

Best = primary-arm seed with highest joint success under best cap at `T=256`
(ties: lower seed), plus median seed. Repeat A4 Jacobian (raw / mean-free projected /
relative update) and A1 perturbation-recovery curve at `t in {128, 256, 512}` with cap
active. Registered expectation: cap bounds norm but does not by itself create projected
contraction `< 0.95`; if contraction appears, that is a new finding, not a prediction.
Attractor language still requires plateau + contraction.

## Falsification

- Cap preserves norm but joint success collapses by `T=256` (C1 fail at all `R`): scale is
  necessary but not sufficient; direction drift becomes the binding constraint, and the
  next question is directional, not scalar.
- Only oracle scaling works (C2 fail by > 30 points): the trigger problem is real and
  unsolved; continuous control as formulated is not the answer.
- Cap restores switching but destroys hold (C3 fail): stability-plasticity tradeoff
  reasserts itself at long horizons; report the frontier over `R` rather than a winner.
- Negative results are headline results.


## Execution rules frozen before the first run

- Phase 1 uses the 10 existing randomized-time checkpoints at n=12. Test raw, the
  four continuous caps and the additional input-relative cap first. From the first
  update, clip each provisional token vector by min(1,R/its norm). The controller
  receives only that vector and the current anchor. No reset, change flag, future
  data, elapsed time or labels are supplied. In the input-relative arm set
  R_i = 56 * ||inj(x_i)|| / mean_b ||inj(pre(emb(b)))|| for b=0,1 using the frozen
  network, including bias. This secondary arm cannot rescue a failed primary C1.
- Branch after update t. Use the same bit generator and interior flip as late128.py.
  Unchanged and changed trajectories use the same policy. Strict success means
  final whole-sequence correctness and final eight suffixes correct. Joint requires
  old whole correct before intervention, unchanged whole correct at t+44 and strict
  success. Denominator is all 512, including failures. Damage uses initially correct
  prefix tokens. Latency starts the last uninterrupted correct suffix run, failures
  censored above the horizon. Track state norms every 16 updates.
- Also test 271 and 527 on primary n=12 raw, early caps, input-relative and periodic
  arms to avoid accidental alignment with 32-step boundaries. Periodic scaling follows
  positive updates divisible by 32. Late cap starts after update 32. Global Frobenius
  radius = 56 sqrt(n). Oracle gain scales the entire injected vector, including bias.
- Phase 2 runs remaining inference controls and n=24. Select the pulse/diagnostic
  radius once by median primary joint at 128, larger R on ties. C1 requires a single
  fixed radius meeting both thresholds. C2, C3 and C7 use the selected radius and
  seed medians. C4 uses nearest cap and one-shot alpha to periodic by median achieved
  mean norm at branch, within 10% each, else unmatched. C5 and C6 use t=128.
  C6 is a sensitivity check on reused data. C7 includes permanent as final point.
  Report IQR via linear quantiles, population SD, strict paired wins, full seed rows.
- Diagnostics use time_only_report.probe conventions, first 16 eligible for A4,
  cap inside differentiated transition, lower middle index in descending ranking.
  Phase 3 train-time R=56 uses the previous exact n=12 training schedule with cap
  after each update, including noisy steps. Separate from inference-only claims.
  Neither failure nor success alone proves a causal explanation for direction drift.
