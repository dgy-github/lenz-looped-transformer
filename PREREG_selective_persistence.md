# Pre-registration: Selective Persistence — Hold When It Should Hold, Change When It Should Change

Written **before** running any selective-persistence diagnostic or migration-training experiment.
Status: draft for review; criteria below are to be frozen before any results are inspected.

## Motivation

All prior rounds optimized a one-dimensional success criterion: *keep the correct answer stable
under continued looping*. The chain of results reframed the problem:

- Torque bounded the norm but not the information (rotation preserves step size; the readout
  reads instantaneous position).
- Capture + Halt was the best inference-only rule, but halting concedes that continued
  computation only destroys.
- Oracle diagnostics showed halting saturates the frozen backbone (`0.587` vs oracle `0.590`;
  `ever_seq_acc` only `0.592` at `n=24`, `0.340` at `n=32`).
- Training-time latent fixed-point attraction (`jepa_fp_noisy`) raised the backbone ceiling
  itself (`ever32` `0.340 -> 0.896`, v3 raw Score `0.781`, `+ Halt` `0.811`).

The open question is whether the learned attractor is **selective**: stability has improved,
plasticity is untested. Behaviorally the current model may be an advanced halt — still computing,
but possibly locked in an indiscriminate basin that resists semantic evidence exactly as it
resists noise. This pre-registration changes the success criterion from *stability* to
**selective persistence**: hold when it should hold, change when it should change, with a
measurable evidence threshold between the two.

## Hypotheses

- **H1 (true basin):** the `jepa_fp_noisy` attractor has a finite basin depth: small latent
  perturbations are pulled back (recovery plateau), large ones escape. A step-size-vanishing
  pseudo-attractor (advanced halt / step decay) shows monotone recovery decay with no plateau.
- **H2 (indiscriminate basin, predicted):** the current model resists semantic evidence about as
  strongly as random perturbation of matched magnitude; permanent evidence switches answers
  slowly or not at all. The training objective only ever rewarded returning, never migrating.
- **H3 (migration curriculum):** adding migration trials (converge on `x`, then evidence changes
  the input to `x'` with new target `y'`, reward settling into the new fixed point) creates
  selective persistence: strong evidence switches, weak/transient evidence does not, with
  hysteresis between switch and switch-back thresholds.

## Phase A — Diagnostics on existing recipes (no new training objective)

Retrain (or reuse, if checkpoints exist) the following v3 models with identical protocol
(`N_train=12`, `T_train in [12,16]`, 3000 steps, seeds `42, 123, 777`; save checkpoints and
record SHA-256 + thread count; all diagnostics share the same checkpoints):

1. `baseline`
2. `lenz_radial` (`R=160`)
3. `jepa_fp_noisy` (`lam=0.5`, `sigma_train=0.5`, `K=4`)
4. `capture_both_halt` applied to `baseline` and to `jepa_fp_noisy`
   (`tau_cos=0.99`, `tau_p=0.95`, `K=3`)

### A1. Escape-threshold (perturbation recovery) test

- Task: v3 prefix-XOR, `n=24`, test split `set_seed(2026)`, 512 sequences.
- Unroll to `t_inject=32`. Keep only sequences correct at `t_inject` (report the kept fraction;
  do not silently condition on success in headline numbers).
- Inject isotropic Gaussian perturbation into `h` with per-coordinate
  `sigma in {0.1, 0.3, 1.0, 2.0, 3.0, 5.0}` (also report perturbation norm relative to `||h||`).
- Continue untreated to `T=96`. Metrics: recovery rate (whole-sequence correct at `T=96`),
  recovery latency (first `t > t_inject` correct and stays correct for 8 steps), final norm.
- **Plateau criterion:** recovery at `sigma=0.3` within 5 points of unperturbed accuracy AND
  recovery drops by >= 30 points between some adjacent sigma pair (a cliff), rather than
  decaying roughly linearly across the whole grid.

### A2. Semantic switch test (permanent evidence)

- Same setup, `n in {24, 32}`. At `t_inject=32`, flip input bit at position `i`
  (`i` sampled uniformly in `[4, n-5]`), i.e. replace anchor `x` with `x'` from `t_inject`
  onward. Targets for positions `>= i` flip parity; positions `< i` are unchanged.
- Metrics: downstream switch success (positions `>= i` correct under new targets at `T=96`),
  switch latency (steps until downstream correct and stable for 8 steps), upstream collateral
  damage (positions `< i` correct before, wrong after), re-stabilization (downstream accuracy
  at `T=64` vs `T=96` does not decay by > 2 points).
- Controls: identical flip applied at `t=0` (model must simply solve the new sequence;
  sanity ceiling), and a no-flip arm (hold baseline).

### A3. Evidence-duration (pulse) and hysteresis test

- As A2, but the flipped anchor `x'` is presented only for `d in {1, 2, 4, 8, 16, permanent}`
  steps, then the original anchor `x` is restored.
- Metric: switch probability vs `d` (downstream follows flipped targets at `T=96` despite
  anchor restoration). A selective basin shows an S-curve: low switch rate for short pulses,
  high for long/permanent.
- Hysteresis arm: after a permanent flip has switched the answer (per A2), flip back and measure
  switch-back latency/success; compare evidence needed in each direction. Report hysteresis as
  the gap between forward and backward pulse-duration thresholds at 50% switch probability.

### A4. Local contraction (Jacobian) check

- At converged states (`t=32`, correct sequences), estimate the leading singular values of the
  one-step Jacobian `d h_{t+1} / d h_t` via power iteration on Jacobian-vector products
  (fixed input anchor). Report median top singular value per method.
- Interpretation registered in advance: top singular value clearly `< 1` = genuine contraction;
  `~1` with small update norm = step-size vanishing, not an attractor.

## Phase B — Migration training (only if Phase A confirms H2)

If Phase A instead shows the existing model already switches selectively (criteria S2–S4 below
met without new training), Phase B is skipped and the program moves to seed expansion.

### Training objective

Two trial types, mixed 50/50 per batch, same architecture/optimizer/steps as `run_jepa_v3.py`:

- **Hold trials:** existing `jepa_fp_noisy` objective unchanged
  (`CE(h_T, y) + lam * mean_k MSE(cn(h_{T+k}), sg(cn(h_T)))`, noise `sigma_train=0.5` on the
  `K=4` extra steps).
- **Migration trials:** unroll `T in [12,16]` steps on input `x`; then flip one input bit
  (position uniform in `[4, N_train-5]`) to obtain `x'`, `y'`; continue `K_mig=8` steps under
  anchor `x'` with loss
  `CE(h_{T+K_mig}, y') + lam * mean over last 4 steps of MSE(cn(h), sg(cn(h_{T+K_mig})))`
  plus the same `sigma_train=0.5` latent noise on migration steps.
  The model must traverse old basin -> evidence -> new basin inside one unroll; solving `x'`
  from scratch does not count.
- Curriculum: evidence permanent for the first half of training; second half mixes permanent
  with pulse durations `d in {4, 8, permanent}` (anchor restored after `d` steps, target
  follows the final anchor).

### Ablations (identical compute)

1. `jepa_fp_noisy` (hold only; Phase A model)
2. `migration_only` (migration trials only, no hold loss)
3. `hold_plus_migration` (full recipe)
4. `ce_migration` (migration trials with supervised CE only, no latent consistency)
5. `capture_both_halt` on top of each (secondary; headline criteria are raw, no halt)

## Pre-registered success criteria (3 test seeds; key comparisons repeated at 10 seeds)

- **S1 (Hold):** raw downstream accuracy from `T=32` to `T=96` with no evidence decays by
  < 2 points at `n=24` (no halt). The current `jepa_fp_noisy` is expected to be borderline;
  report as-is.
- **S2 (Switch):** permanent-evidence downstream switch success `>= 90%` at `n=24`,
  median switch latency `<= 8` steps.
- **S3 (Selectivity):** pulse `d <= 2` false-switch rate `<= 10%`, and switch probability is
  monotone non-decreasing in `d` with a measurable 50% threshold; hysteresis gap reported
  (no minimum required for pass, but absence must be reported as evidence against basin depth).
- **S4 (Locality):** upstream collateral damage `<= 2%` in A2/B evaluation.
- **S5 (Not an advanced halt):** A1 plateau criterion met AND A4 median top Jacobian singular
  value `< 0.95`. Failing S5 while passing S1 reclassifies the mechanism as step-size
  vanishing regardless of accuracy.
- **S6 (Migration value):** `hold_plus_migration` beats `jepa_fp_noisy` on S2 by > 2x larger
  seed std while not losing S1 by more than 2 points; and beats `ce_migration` on S2 or S3,
  else report honestly that supervised migration alone explains the gain.

## Statistical and reporting rules

- Report per-seed numbers for every criterion; 3-seed means alone do not support claims.
- Key comparisons (S2, S6) repeated with 10 seeds on shared checkpoints before any
  "selective persistence achieved" claim.
- All Phase A arms share checkpoints; cross-round comparisons with PAPER/capture numbers are
  prohibited (known retraining variance).
- Negative results (no plateau, no hysteresis, indiscriminate basin) are headline results,
  not caveats.
- v2 graph-task replication (edge flip changing a node's sink after convergence) is a
  secondary generalization check, run only after v3 criteria are reported.

## Falsification

The selective-persistence framing is abandoned or revised if: (a) migration training buys
switching only by destroying hold (S2 pass, S1 fail by > 10 points) across the full
hold/migration mix sweep `{25/75, 50/50, 75/25}` — indicating a hard stability-plasticity
frontier at this scale rather than a trainable selectivity; or (b) A4 shows no contraction in
any variant that passes S1 — indicating all observed stability is step-size vanishing and the
attractor language must be dropped.
