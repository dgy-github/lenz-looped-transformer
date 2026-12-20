# Pre-registration: Randomized Migration Timing — Time-Agnostic Evidence Response

Written **before** running any randomized-migration training. Status: **FROZEN before training**. The companion SHA-256 file binds the protocol bytes.
The 70% stage target (R2) is retained. Review amendments incorporated: `K_mig` extended
8 -> 24 steps, propagation-adjusted latency, interpolation/extrapolation/strict-rate
distinctions, and a `randomized_length_only` ablation arm.
Builds on `PREREG_selective_persistence.md`, `SELECTIVE_PROTOCOL.md`,
`SELECTIVE_A_RESULTS.md`, `SELECTIVE_B_RESULTS.md`, `results_selective_pilot12.json`.

## Motivation: what the previous round established

- **Phase A (diagnostics):** `jepa_fp_noisy` essentially cannot switch. At `n=24`, paired
  switches were `2/1164`; per-seed switch rates `0.000–0.012`. No escape plateau (A1 false in
  every arm); raw/centered Jacobian norms `1.55–2.80`. Functional switching failed. Matched-noise equivalence remains untested.
- **Phase B (fixed-schedule migration curriculum):** `hold_plus_migration` destroyed length
  extrapolation (`Hold32` at `n=24` collapsed to `0.006–0.023` vs `0.707–0.953` for
  `jepa_fp_noisy`). `migration_only` reached switch `0.403` at `n=24` but with
  `Hold32` only `0.020–0.092` — it never converged to the old answer first, so that switch
  rate does not count as selective updating. S6 failed (gain `0.0007` vs threshold `0.0121`).
- **n=12 pilot (exploratory):** `hold_plus_migration` switches strictly when evidence is
  injected at `t=14` (`378–445/512`) and not at all at `t=32` (`0/512` all seeds).
  Only one case was eligible at t=32 across seeds. A fixed-stage policy remains a hypothesis.

Verdict carried forward: long-run reliable switching ❌, selective updating under length
extrapolation ❌, true local contraction attractor ❌. Progress is real but narrow:
short-range, fixed-schedule switching is learnable.

## Hypothesis

Randomizing **when** migration happens — together with training length and pre-evidence hold
duration — forces the model to decouple *evidence* from *computation stage*, producing
switching that generalizes to unseen injection times and extrapolated lengths, without
destroying hold performance.

Registered sub-hypotheses:

- **H4 (timing generalization):** a model trained with randomized migration times switches at
  held-out injection times (never trained) nearly as well as at trained times; a
  fixed-schedule control collapses off-schedule (replicating the pilot's t=14 vs t=32 gap).
- **H5 (hold preservation):** mixing randomized-length training (`n` in `[12,24]`) prevents
  the Phase B hold collapse at `n=24`.
- **H6 (selectivity):** with pulse-duration randomization, weak evidence (`d<=2`) rarely
  switches and permanent evidence usually does, at both trained and held-out times.

## Training protocol

Architecture, optimizer, and base objective as in `run_jepa_v3.py` / `selective_migration.py`
unless stated. All arms: 3000 AdamW steps, batch 128, one CPU thread per worker. Actual token-steps vary by arm and are logged;
checkpoint every 100 steps with resume (mechanism already in place); save final checkpoints
with SHA-256 and thread count.

### Randomization (treatment arm)

Use a seed-specific schedule independent of the model RNG. Shuffle 1500 hold and 1500 migration batches. Sample length and injection time independently per batch, pulse and position per example. The reference uses 3000 hold batches.

- **Training length** `n ~ Uniform{12, 16, 20, 24}` (hold trials use the same length mix).
- **Migration time** `t_mig ~ Uniform{8, 12, 16, 20, 24, 28, 36, 44}` — note the deliberate
  gaps: evaluation probes held-out times `{10, 18, 32, 40, 52, 64}` never used in training.
- **Pre-evidence hold:** the model unrolls on anchor `x` until `t_mig` (so hold duration is
  randomized implicitly by `t_mig`); no pre-flip loss on migration batches. Hold batches use CE at T uniform in 12..16 and four noisy extra steps as before.
- **Evidence pulse duration** `d ~ {2, 4, 8, permanent}` with probabilities
  `{0.2, 0.2, 0.2, 0.4}`; target follows the final anchor.
- **Flip position** `i ~ Uniform[4, n-5]`.

Loss after `t_mig`: as Phase B migration (`CE` to final target + latent fixed-point
consistency around the new state, `lam=0.5`, `sigma_train=0.5` latent noise), over a
`K_mig=24`-step post-evidence window (extended from Phase B's 8 steps, which was shorter
than the propagation distance across an extrapolated suffix and could not distinguish
"cannot switch" from "has not finished switching"). CE is applied at the final step and
latent consistency over the final 4 steps; intermediate steps are unsupervised transit.
All migration arms use the same 24-step window, including step 24 in the four-state mean. Noise is applied to every extra update. The CE arm drops both latent losses only. Hold trials
(50% of batches) keep the `jepa_fp_noisy` objective at the same randomized lengths.

### Arms (3 seeds each: 42, 123, 777)

1. `jepa_fp_noisy` reference (fixed `n=12`, no migration; Phase A model, retrained under
   identical checkpointing for comparability).
2. `fixed_schedule_migration` (fixed t=14, n=12, same pulse distribution as treatment) — control for
   H4; expected to replicate on-schedule-only switching.
3. `randomized_migration` (full treatment above).
4. `randomized_time_only` (randomized `t_mig` and pulse, but fixed `n=12`) — isolates whether
   length randomization is load-bearing for H5.
5. `randomized_length_only` (randomized training length `n in {12,16,20,24}`, but fixed
   migration time t=14 and identical randomized pulses) — the complementary ablation:
   isolates whether timing randomization is load-bearing for H4, holding length exposure
   equal to the treatment.
6. `ce_randomized_migration` (treatment with supervised CE only, no latent consistency) —
   isolates the latent term under the new schedule.

## Evaluation protocol

Identical diagnostic harness to Phase A/B (`SELECTIVE_PROTOCOL.md` definitions: branch after
step 32 for headline `n=24/32` numbers, entire-suffix downstream success, latency censored at
horizon, S4 counts initially-correct prefix tokens), plus an injection-time sweep:

- **Lengths:** `n in {12, 24, 32}`, 512 sequences each, `set_seed(2026)`.
- **Injection times, three registered categories** (never pooled into one "held-out" number):
  trained `{8, 16, 24, 36}`; **time interpolation** `{10, 18, 32, 40}` (untrained times
  inside the trained range `[8, 44]`); **time extrapolation** `{52, 64}` (beyond the latest
  trained migration time). Horizon `T=96`; for late injections the remaining latency budget
  shrinks, so censoring is reported per injection time. Also report t=14 as a separate fixed-control probe, excluded from category means.
- **Switch rates, two registered units:** *downstream switch rate* = entire suffix
  (positions `>= i`) correct under new targets at horizon; **strict switch rate** =
  among cases fully correct at the branch, still correct at 96 without a flip, and independently solvable at 96 from the changed input, require the entire new answer at 96 and a correct suffix throughout the last eight steps. Report numerator, denominator and coverage. Zero eligible means undefined, never a pass. Also report unconditional stable success. Headline criteria use
  the strict rate; downstream rate is reported alongside so partial/locality failures are
  visible rather than hidden inside one number.
- **Propagation-adjusted latency:** local mixing moves information one position per step, so
  a flip at position `i` in length `n` cannot affect the final token before
  `d_min = (n-1) - i` steps. Report raw latency and **excess latency**
  `latency - d_min` (median and IQR, failures censored). Excess latency is the registered
  latency metric for criteria. Use the start of the final correct suffix run lasting at least eight steps. Keep strict failures as right-censored (rank after all successes for quantiles). Report negative excesses as possible guesses. The raw latency is reported for comparability with Phase A/B.
- **Evidence:** permanent flip (headline), pulses `d in {1, 2, 4, 8}` (selectivity curve),
  reverse flip after stable forward switch (hysteresis, threshold = first duration crossing
  50%, undefined if no qualifying cases).
- **Hold:** no-evidence arms at every length; report `Hold32`, decay `32->96`, and raw score.
- **Attractor diagnostics:** A1 escape-recovery curve and A4 Jacobian (raw, mean-free
  projected, relative update size) repeated for the treatment arm; S5 interpretation follows
  the protocol addendum (raw spectral norm `>= 1` alone does not diagnose vanishing updates).

## Pre-registered criteria

Gate order is part of the registration: **hold first**. Switch numbers from any arm failing
R1 are reported but do not count toward R2–R4 claims (the `migration_only` lesson).

- **R1 (Hold gate):** treatment `Hold32` at `n=24` within 10 points of the `jepa_fp_noisy`
  reference mean, and decay `32->96` < 5 points, in at least 2 of 3 seeds.
- **R2 (Switch at trained times):** permanent-evidence **strict** switch rate `>= 70%` at
  `n=24` averaged over trained injection times, median **excess latency** `<= 4` steps beyond
  the propagation minimum `d_min`. Report raw median <=12 and strict rate >=90% as stretch goals. n=24 is in training for mixed-length arms. Only n=32 tests length extrapolation.
- **R3 (Timing generalization, H4), split by category:** (a) *interpolation* strict switch
  rate within 15 points of trained-time rate at `n=24`; (b) *extrapolation* (`t_inject`
  52/64) each reported separately, requiring a drop of at most 20 points vs trained and >=50% — extrapolation
  failure does not fail R3(a), and interpolation success does not claim extrapolation;
  (c) treatment beats both `fixed_schedule_migration` and `randomized_length_only` at
  interpolation times by > 2x larger seed std (timing randomization, not length exposure,
  must be the load-bearing factor).
- **R4 (Length extrapolation):** strict switch `>= 50%` at `n=32` (trained times) with
  R1-style hold decay < 10 points at `n=32`; interpolation/extrapolation split reported at
  `n=32` as in R3.
- **R5 (Selectivity, H6):** pulse `d<=2` false-switch `<= 10%` at `n=24`, switch probability
  monotone in `d`, 50% threshold finite (not permanent-only); hysteresis gap reported,
  absence reported as evidence against basin depth.
- **R6 (Locality):** upstream collateral damage `<= 2%` at `n=24` permanent evidence.
- **R7 (Latent term value):** treatment beats `ce_randomized_migration` on R2 or R3 by
  > 2x larger seed std, else report insufficient evidence of added latent-term value.

## Statistical and reporting rules

- Use zero-based positions. R1 uses a lower bound of reference mean minus 0.10. Apply to each arm.
- For each seed use equal time weights within categories, then equal seed weights. Missing strict cells block category claims. Use pooled eligible samples within seed for R2 latency. Report uncensored counts. R3(a) uses absolute gap. R7 compares trained or interpolation rates. Use population SD.
- R5 and R6 use trained and interpolation groups separately. Apply the same strict eligibility to pulses. Reverse pulses start at step 96 on strict permanent successes and run 64 steps, restoring the changed input after each finite reverse pulse. Report undefined thresholds explicitly.
- The initial run tests only the 50/50 mixture. No inference about other ratios until tested.

- Per-seed numbers for every criterion; paired counts (old correct at branch, fresh new
  correct) reported alongside unconditional rates, as in Phase A/B.
- No achievement claim before 10-seed confirmation of R1–R3 on shared checkpoints.
- The n=12 pilot remains exploratory; it motivates H4 but is not evidence for it.
- Negative results (hold collapse again, timing gap persists, no hysteresis) are headline
  results.

## Falsification

- If `randomized_migration` passes R1 but interpolation-time switching still collapses
  (R3(a) gap > 30 points), the fixed-stage-policy explanation is wrong or incomplete; the
  bottleneck is elsewhere (e.g. state geometry at long unrolls) and timing randomization
  is not the lever. Extrapolation-only failure (R3(b)) with interpolation intact instead
  bounds the claim to the trained time range and motivates widening the `t_mig` range,
  not abandoning the approach.
- If every arm that switches fails R1 across hold/migration mixes `{25/75, 50/50, 75/25}`,
  report a trade-off limited to the tested curricula, budget and architecture, and stop curriculum variants until the architecture or objective
  class changes.
- If R2–R4 pass but A1/A4 still show no plateau and no projected contraction, the correct
  claim is "learned time-agnostic evidence response", not "attractor" — language follows
  diagnostics.
