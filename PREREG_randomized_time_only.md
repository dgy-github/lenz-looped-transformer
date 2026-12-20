# Pre-registration: Randomized Time Only — Primary Experiment

Frozen before the extension. The previous frozen six-arm experiment already evaluated
42, 123 and 777 and motivated this selection. Retain the specified ten seeds and report
the seven fresh seeds separately. Only the latter are independent of model selection.
Re-evaluate every checkpoint at the new horizon. Reuse exact matching checkpoints
after verifying hashes. The primary arm is randomized_time_only.
Builds on `PREREG_selective_persistence.md`, `SELECTIVE_PROTOCOL.md`,
`SELECTIVE_A_RESULTS.md`, `SELECTIVE_B_RESULTS.md`, `results_selective_pilot12.json`.

## Motivation

- Phase A: `jepa_fp_noisy` cannot switch (paired `2/1164` at `n=24`); no escape plateau;
  Jacobian norms `1.55–2.80`. Stability without plasticity.
- Phase B: fixed-schedule migration destroyed length extrapolation
  (`hold_plus_migration` Hold32 `0.006–0.023` at `n=24`); `migration_only` switch `0.403`
  did not count because hold had collapsed.
- n=12 pilot: switching works at the trained stage (`t=14`: strict `378–445/512`) and
  vanishes off-schedule (`t=32`: `0/512`). The open question is whether randomizing
  migration time alone produces a time-agnostic evidence response.

## Primary hypothesis

**H4 (primary):** Training with randomized migration time `t_mig` (fixed training length
`n=12`, randomized evidence pulse) yields strict switching at untrained injection times —
interpolation inside the trained range and extrapolation beyond it — while preserving hold,
whereas a fixed-schedule control switches only on-schedule.

Secondary: H6 selectivity (weak pulses rarely switch, permanent evidence usually does);
length extrapolation of switching to `n=24/32` is reported but is **not** a primary claim
of this registration, since length is not randomized in the primary arm.

## Arms (10 seeds each)

Seeds, fixed in advance: `42, 123, 777, 1, 2, 3, 5, 8, 13, 21`.
Ten-seed results are the confirmatory standard for this registration; no separate
confirmation round is required before claims, and no seed may be dropped post hoc
(training collapse is a reported outcome, counted as failure of the relevant gate).

1. **`randomized_time_only` (primary):** `n=12` fixed; per migration trial
   `t_mig ~ Uniform{8, 12, 16, 20, 24, 28, 36, 44}`;
   pulse `d ~ {2, 4, 8, permanent}` with probabilities `{0.2, 0.2, 0.2, 0.4}`;
   flip position `i ~ Uniform[4, n-5]`; `K_mig=24`-step post-evidence window
   (CE final step, latent consistency final 4 steps, `lam=0.5`, `sigma_train=0.5`);
   50% hold trials with the `jepa_fp_noisy` objective.
2. `fixed_schedule_migration` (control): Phase B recipe, fixed migration stage, `n=12`,
   t=14, same pulse distribution and K_mig=24.
3. `jepa_fp_noisy` (reference): no migration, `n=12`.
4. `ce_randomized_time_only` (ablation): primary arm with supervised CE only, no latent
   consistency — isolates the latent term.

All arms: identical step count, batch size (128), 3000 steps, variable token-step budgets; checkpoint every 100 steps with
resume; final checkpoints saved with SHA-256.

## Evaluation protocol

512 sequences per cell, `set_seed(2026)`, definitions per `SELECTIVE_PROTOCOL.md`.
Primary length `n=12`; `n=24/32` reported as secondary length-extrapolation.

### Injection times: interpolation vs extrapolation

- Trained: `{8, 16, 24, 36}`.
- **Time interpolation:** `{10, 18, 32, 40}` (untrained, inside trained range `[8,44]`).
- **Time extrapolation:** `{52, 64, 96, 128}` (beyond latest trained migration time).

### Fixed post-injection compute budget

Every injection time is evaluated with the **same post-injection budget**
`Delta = 44` steps: horizon `T = t_inject + 44` (so extrapolation cells run to
`T = 96, 108, 140, 172`). This removes the confound in the previous draft, where late
injections had less remaining compute before a fixed `T=96` horizon. Latency is censored
at `Delta`; censoring counts are reported per cell. Hold decay is measured over matched
windows (`t -> t+44` with no evidence) at the same absolute times, so long-run hold and
long-run switching are compared at equal compute.

### Metrics

- **Strict switch rate** (headline): entire downstream suffix correct under new targets,
  upstream prefix fully intact, downstream correct for the final 8 consecutive steps.
- Downstream switch rate reported alongside.
- **Excess latency:** raw latency minus propagation minimum `d_min = (n-1) - i`;
  median and IQR per cell.
- Pulse selectivity curve `d in {1, 2, 4, 8, permanent}` at trained, interpolation, and
  one extrapolation time (`t_inject=64`); reverse-flip hysteresis as before.
- Upstream collateral damage (S4 definition).

## Pre-registered criteria (10-seed means unless stated)

Gate order: hold first. Switch numbers from arms failing T1 are reported but do not count
toward T2–T4 claims.

- **T1 (Hold gate):** primary arm hold accuracy at `n=12` within 10 points of
  `jepa_fp_noisy` reference at matched windows, decay over `Delta=44` < 5 points,
  in at least 8 of 10 seeds.
- **T2 (Trained-time switch):** strict switch `>= 70%` at `n=12` averaged over trained
  injection times (stage target retained from review), median excess latency `<= 8`.
- **T3 (Interpolation):** interpolation strict switch within 15 points of trained-time
  rate; primary beats `fixed_schedule_migration` at interpolation times by > 2x larger
  seed std.
- **T4 (Extrapolation):** strict switch `>= 50%` at `t_inject=52` and `64`;
  `96` and `128` reported with a `>= 50%` stage line each, failure there bounds the claim
  to the tested range rather than failing T3. Excess latency at extrapolation within
  2x of trained-time median.
- **T5 (Selectivity):** pulse `d<=2` false-switch `<= 10%`, switch probability monotone
  in `d`, finite 50% threshold, at trained and interpolation times.
- **T6 (Locality):** upstream collateral damage `<= 2%`.
- **T7 (Latent term):** primary beats `ce_randomized_time_only` on T3 or T4 by > 2x
  larger seed std, else report supervised migration under randomized timing explains
  the gain.

## Best-model diagnostics (Jacobian + perturbation recovery)

"Best model" is defined in advance to prevent cherry-picking: among primary-arm seeds
passing T1, the seed with the highest interpolation strict switch rate at `n=12`
(ties broken by lower seed number). On that checkpoint, and on the median seed by the
same ranking, run:

- **A4 Jacobian:** raw, mean-free projected spectral norm, and relative update size
  (protocol addendum method: 12 JVP/VJP iterations, first 16 eligible samples), at
  `t in {32, 64, 128}` no-evidence states.
- **A1 perturbation recovery:** escape-threshold curve — perturb converged states with
  Gaussian noise `sigma in {0.1, 0.25, 0.5, 1, 1.5, 2, 3}`, measure recovery to correct
  suffix within 44 steps; plateau presence judged as in Phase A.
- Interpretation rule: attractor language requires a recovery plateau **and** projected
  contraction `< 0.95`. Passing T2–T4 without both supports only "learned time-agnostic
  evidence response", not "attractor".

## Falsification

- Interpolation collapse (T3 gap > 30 points) despite T1 passing: fixed-stage explanation
  wrong or incomplete; timing randomization is not the lever.
- Extrapolation-only failure: claim bounded to trained time range; next step is widening
  the `t_mig` training range, not abandoning the approach.
- Every switching arm fails T1 across hold/migration mixes `{25/75, 50/50, 75/25}`:
  hard stability-plasticity frontier at this scale; stop curriculum variants until the
  architecture or objective class changes.
- Negative results are headline results; per-seed tables for all criteria.

## Frozen execution details

Use the previous randomized_train.py schedules, per-batch time, per-example pulse and
single CPU thread. CE-only uses the primary schedule with both latent losses removed.
Add t=14 as a separate control. Compare strict rates on all 512 trials as defined above.
Also report eligibility-conditioned rates (whole sequence correct at branch, unchanged
end and fresh changed end) and counts. T1 uses mean suffix accuracy over all 12 matched
endpoints vs reference mean minus .10 and mean signed decay <.05 per seed.
Use equal time then seed weights. Failed trials rank last for latency; use the start
of the final correct suffix run. T2 uses pooled trained trials; T4 latency at 52 and 64
separately. Undefined medians cannot pass. T5 checks category means including a finite
pulse crossing. Reverse pulses start from successful permanent endpoints with 44 steps.
T6 averages all registered times. T7 compares interpolation or mean 52/64 rates with
population SD. Failure to clear the margin does not establish equivalence.
For diagnostics choose the lower middle index in descending performance order.
A1 uses final suffix recovery on initially whole-correct cases and .25 as the small-noise
point replacing .3. A4 reports singular values, not eigenvalue magnitudes.
