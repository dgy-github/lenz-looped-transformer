# Pre-registration: Causal Intervention on Error Recovery — Does Scale Control Help a Wrong State Return?

Written **before** running any error-recovery fork experiments.
Status: **FROZEN 2026-12-21** (five pre-freeze revisions + mechanism sub-study M1-M3 +
natural-error pool expanded to 2048/seed). Criteria below are frozen before results.
Builds on `PREREG_continuous_scale_control.md`, `CONTINUOUS_ADJUDICATION.md`,
`LATE128_RESULTS.md`.

## Motivation

All previous rounds measured prevention: keeping a correct state correct (hold) and
letting new evidence change it (switching). Continuous state-scale control (cap56)
achieved joint success median 77% at T=512 injection, 6 of 7 frozen criteria passed.
Unanswered: once the hidden state is **already wrong**, does radial/scale constraint
merely prevent further scale blow-up, or does it actively help the wrong state re-enter
the correct answer's basin? That is the difference between damage prevention and
autonomous error correction.

## Causal design: fork from identical wrong states

For each eligible wrong state, the full recurrent state (per-token `h`, capture masks,
step count) is copied bit-identically into every arm. Arms differ **only** in the
constraint applied from the fork point onward. Input is fixed within a condition.
Any recovery difference is therefore attributable to the constraint, not to state,
input, or history differences.

### Wrong-state eligibility

A state is eligible when, under cap56 running conditions, the whole-suffix answer has
been **stably wrong for at least 8 consecutive steps** (excludes transient flicker).
Two error sources, reported separately, never pooled:

- **Natural drift errors:** states that became wrong during long no-evidence running
  (fork at T in {128, 256, 512}, whichever first yields stable error; record fork time).
- **Perturbation errors:** correct converged states perturbed with per-token Gaussian
  noise rescaled so each token's noise norm equals `sigma` x that token's current norm,
  `sigma in {0.5, 1, 1.5}`, then run 8 steps under cap56; eligible if stably wrong
  thereafter.

Eligibility selects wrong states that are already cap56-resistant (stably wrong for
8 steps under cap56). The estimand is therefore recovery of cap56-resistant wrong
states, not of wrong states in general. This selection biases against the cap56 arm;
a null result licenses only "no recovery effect on cap56-resistant errors", not
"scale control does not aid recovery". States collected under cap80/cap112 provenance
are reported as a separate stratum, since the cap56 arm's immediate projection at
fork is itself part of the treatment there. At most one fork state per sequence per
error source (the first eligible point); fork counts are reported as distinct
sequences, not fork events.

Target: at least 200 eligible wrong states per seed per error source where available;
if natural errors under cap56 are too rare (expected, given 92% hold at T=512), collect
them from cap80/cap112 running conditions as well and record provenance — fork arms are
still identical-state comparisons, but provenance is a registered covariate.
Models: `randomized_time_only`, 10 seeds, n=12 primary, n=24 secondary.
2048 sequences per seed as the natural-error sampling pool (expanded from 512 before
freezing: at 92.3% hold under cap56, 512 sequences yield only ~39 natural errors per
seed, underpowering E6), `set_seed(2026)`; perturbation pool 512 per seed.

### Arms (constraint from fork point onward)

1. `none` — constraint removed.
2. `cap56` — retained (reference).
3. `cap40` — tightened.
4. `cap80` — loosened.
5. `cap112` — strongly loosened (near-removal control).
6. `lenz80` — original Lenz update damping, R=80 (mechanism control: damping the
   increment vs projecting the state).
7. `oracle_rescale` — one-time `h *= 0.25` at fork, then no constraint (tests whether
   a single scale reset suffices for recovery, vs continuous enforcement).

### Input conditions (separate adjudication)

- **Self-recovery:** input unchanged (old anchor). Question: does the state return to
  the old correct answer's basin on its own?
- **Correctability:** new evidence injected at fork (permanent flip, as in switching
  protocol). Question: can new information still correct an already-wrong state?
  Correctness is scored against the **new** (post-flip) answer; returning to the old
  answer counts as non-recovery. States already matching the new answer at fork are
  ineligible for this condition and excluded before forking (count reported).

### Horizon and metrics

Run 128 steps post-fork, then a further 128 steps for re-error measurement
(total 256 post-fork).

- **Recovery probability:** fraction reaching whole-suffix correctness sustained
  8 consecutive steps within 128 steps post-fork.
- **Recovery time:** steps to first sustained-correct point, minus propagation minimum
  `d_min` (`d_min = 0` in self-recovery; switching-protocol propagation minimum in
  correctability); median/IQR, failures censored at 128. If fewer than half of states
  recover, median recovery time is reported as censored (>128) and E5 is judged not
  met; the 25th percentile among recovered states is reported descriptively.
- **Re-error rate:** among recovered states, fraction becoming stably wrong again
  (8 consecutive wrong steps) within the following 128 steps.
- **Norm trajectory:** per-token norm mean/p90 logged every 8 steps post-fork, aligned
  to recovery time for recovered states (does recovery coincide with norm entering a
  specific band?).
- Upstream collateral damage during recovery (prefix tokens initially correct).

## Hypotheses

- **H10 (constraint aids recovery):** cap56 recovery probability exceeds `none` by
  >= 20 points (median across seeds) in at least one input condition.
- **H11 (intervention point matters again):** `lenz80` recovery is closer to `none`
  than to cap56 — update damping does not restore basin entry, state projection does.
- **H12 (scale window for correction):** cap40 recovers fastest (lowest median recovery
  time) but with the highest re-error rate; cap56 has the best recovery × (1 - re-error)
  product. Registered prediction, not a requirement.
- **H13 (continuous > one-time):** cap56 recovery exceeds `oracle_rescale` recovery,
  because re-accumulation after a one-time reset re-dilutes corrective updates.

## Pre-registered criteria

- **E1:** H10 holds in self-recovery or correctability (report both; claim only the
  condition(s) that pass).
- **E2:** cap56 recovery probability >= 50% median in the passing condition
  (absolute level, not only relative gain).
- **E3:** re-error rate under cap56 <= 20% among recovered states.
- **E4:** H11 ordering: recovery(none) <= recovery(lenz80) < recovery(cap56), medians.
- **E5:** recovery-time median excess <= 32 steps under cap56 in the passing condition.
- **E6:** results reported per error source; a claim of "autonomous error correction"
  requires E1–E3 in **natural drift** errors, not only perturbation errors.

## Statistics and reporting

Per-seed tables, median + IQR headline. Paired comparisons across arms on identical
fork states (win counts per seed). Eligible-state counts and provenance reported;
seeds with < 50 eligible natural errors are flagged, not dropped. Negative results
are headline results.

## Falsification

- If no arm recovers above 20% in either condition: scale control prevents errors but
  does not correct them; the basin metaphor is wrong for wrong states, and autonomous
  correction needs a different mechanism (e.g. explicit error signal or reset).
- If `none` recovers as well as cap56: recovery is intrinsic dynamics, constraint is
  irrelevant post-error; scale control's role is prevention only.
- If `lenz80` matches cap56: intervention point does not matter for recovery, revising
  the C-round conclusion's scope to prevention/switching only.
- If recovery occurs only under correctability, not self-recovery: the system is
  correctable by evidence but not self-correcting — claim accordingly, do not blur.

## Mechanism sub-study: correction of existing computation vs restart

Registered question: when scale contraction restores correctness, is the model
**correcting computation already present in the wrong state**, or is contraction a
soft **restart** that recomputes from a near-initial scale? The two accounts make
opposite predictions and are adjudicated by three discriminating tests, run on the
same fork states in whichever input condition passes E1 (both if both pass).

### M1. Information ablation (primary discriminator)

Additional fork arms, all under cap56 after fork:

8. `scramble_cap56` — before fork continuation, apply a random orthogonal rotation
   to each token's `h` (norm preserved exactly, direction destroyed), then cap56.
9. `reset_cap56` — replace `h` with the input anchor embedding (fresh state), then cap56.
10. `shuffle_cap56` — permute token states across positions (norms and direction set
    preserved, position assignment destroyed), then cap56.

Predictions: under **correction**, scramble/shuffle recovery collapses toward reset
level (retained information was load-bearing). Under **restart**, scramble recovery
≈ cap56 recovery (retained direction was irrelevant; only scale mattered).

- **M1 criterion:** correction account requires recovery(cap56) - recovery(scramble)
  >= 20 points (median) AND recovery(scramble) within 15 points of recovery(reset).
  Restart account requires recovery(cap56) - recovery(scramble) <= 10 points.
  Intermediate outcomes are reported as mixed, not forced into either account.

### M2. Recovery time vs fresh-computation time

For each fork sequence, measure fresh-computation time: steps from t=0 (anchor state,
cap56) to first sustained whole-suffix correctness on the same input/answer.
Compare paired against recovery time from fork.

- **M2 criterion:** correction account requires median recovery time <= 50% of median
  fresh-computation time (paired per sequence). Restart account predicts ratio ≈ 1
  (registered band 0.8–1.25).

### M3. Linear probe of the wrong state

Train a linear probe (logistic regression per suffix position) on held-out sequences
to decode the correct answer bits from the wrong state's per-token `h` at fork.
Probe training uses separate sequences from fork evaluation; report AUC/accuracy
against chance and against probe accuracy on correct states.

- **M3 criterion:** if probe accuracy on wrong states is within 10 points of correct
  states while behavioral output is wrong, answer information is present but
  dynamically inaccessible — supporting correction-via-scale. If probe accuracy is
  near chance, information was lost and recovery must be recomputation.

### Mechanism verdict rule

"Correction of existing computation" is claimed only if M1 and M2 both pass in the
correction direction (M3 reported as supporting/contradicting evidence).
"Restart" is claimed only if M1 and M2 both land in the restart bands.
Any other combination is reported as unresolved/mixed with per-test numbers.
