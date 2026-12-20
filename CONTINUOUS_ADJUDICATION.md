# Continuous scale control | Adjudication against frozen C1–C7

Data: `CONTINUOUS_DATA.md` / `CONTINUOUS_RESULTS.csv` (760 inference results, 76 combinations,
10 seeds each), `continuous_diagnostics.json`. Preregistration:
`PREREG_continuous_scale_control.md` (frozen, SHA-256 verified). Training-time R=56 arm is
still running and is excluded from this inference-only adjudication, per registration.
All rates are percent; medians across seeds unless stated. Primary length n=12.

## Criterion-by-criterion verdict

| Criterion | Requirement | Observed | Verdict |
|---|---|---|---|
| C1 Long-run joint success | cap joint median >= 50 at T=256, >= 40 at T=512 | cap56: 77.54 at 256, 77.05 at 512 (raw: 0.00 / 0.00) | **Pass**, wide margin |
| C2 No oracle needed | best cap within 15 pts of oracle alpha=0.25 at T=128 | cap56 87.79 vs oracle 73.44 | **Pass**; continuous control exceeds oracle |
| C3 Hold not sacrificed | cap hold at 512 >= raw and >= 60 | cap56 hold 92.29 vs raw 0.68 | **Pass** |
| C4 Scale, not timing | cap / periodic / oracle pairwise within 15 pts at matched norm | cap56 87.79, oracle 73.44 (gap 14.35), periodic 65.14 (gap 22.65) | **Partial / strict fail** on periodic arm |
| C5 Complementarity (H9) | equal-norm scaling joint >= 40 primary, < 15 each other family | oracle_norm56: primary 56.84; fixed-schedule 0.78, JEPA 0.49, CE 0.00 | **Pass** |
| C6 Alpha confirmation | alpha=0.25 within 10 pts of sweep maximum | sweep medians: 0.125 -> 72.85, 0.25 -> 73.44, 0.375 -> 69.14, 0.5 -> 42.38 | **Pass**; interior plateau, not a lucky point |
| C7 Selectivity | pulse d<=2 false-switch <= 10, monotone in d | d=1,2,4,8 stable switch 0.00; permanent 77.54 | **Pass** literally; see caveat |

Score: **6 pass, 1 partial (C4)**.

## Reading of each result

**C1/C3 — long-run hold and switching coexist.** Under cap56, joint success is nearly flat
from T=128 to T=512 (87.79 -> 77.54 -> 77.05) and hold stays above 92. Without control both
collapse to ~0 by T=256. Direction drift is not the binding constraint out to 512 steps at
this scale; state scale was.

**C2 — the trigger problem is solved in this setting.** An injection-blind controller active
from step 0 beats scaling applied at the known injection moment, because it also maintains
the pre-injection state in the plastic regime (hold 95.12 at T=128 vs oracle-arm hold 91.99,
and the gap widens with horizon: oracle alpha=0.25 joint falls to 1.46 at T=256 and 0.00 at
512, since one-time scaling does not stop re-accumulation).

**C4 — scale is the main variable, timing/phase is secondary but real.** Oracle scaling at
matched target norm lands within the registered 15-point band of the cap. Periodic rescaling
(h *= 0.5 every 32 steps) reaches only 65.14 at T=128, 22.65 points below cap56 — outside
the band. Periodic control lets norm oscillate between rescales, so achieved scale at
injection depends on phase (periodic joint at step 271, just after a rescale boundary, is
75.78 vs 60.45 at 256). Registered conclusion: achieved state scale explains most of the
effect; continuous enforcement adds a real increment over intermittent enforcement. H8 is
supported in its weak form, rejected in its strict form.

**C5 — complementarity confirmed, confound removed.** Scaling every family to the same
absolute norm 56 restores switching only in the randomized-time migration model (56.84).
Fixed-schedule migration recovers partially under continuous cap56 (joint median 17.77 at
T=256, hold 46.58) — it learned some migration ability, but far below the primary model.
JEPA-only and CE-only models do not recover under any scale intervention (joint medians
<= 0.59 and 0.00). Scale control unlocks a learned capability; it does not create one.
Randomized-time migration training and scale control are complementary, as hypothesized.

**C6 — alpha=0.25 confirmed.** The sweep shows a plateau (0.125–0.375 within ~4 points),
consistent with restoring the early-computation scale (norm ratio 55.8/188.8 = 0.296)
rather than a finely tuned constant.

**C7 — selectivity passes, with an extreme threshold.** Pulses up to d=8 produce zero
switching; only permanent evidence switches. This satisfies the registered criterion
(false-switch <= 10, monotone), but the 50% evidence threshold lies somewhere between
8 steps and permanent — the system is highly conservative. Whether that is desirable
selectivity or excessive inertia is a design question the criterion did not settle;
a finer pulse sweep (d = 12, 16, 24, 32) is the obvious follow-up.

**Cross-length (secondary):** at n=24, cap56 joint median 78.81 / 69.34 / 66.99 at
T=128/256/512, hold 92.68 / 82.03 / 83.79, vs raw joint ~0. Length extrapolation of
switching, previously failing, is substantially restored by the same controller.
Seed variance remains wide (n=24 cap56 IQR at 512: [30.47, 84.23]).

**Jacobian / attractor diagnostics:** best (seed 5) and median (seed 13) models under cap:
raw Jacobian median 3.30–3.50, centered 3.26–3.51 at T=128/256/512 — far above the 0.95
contraction line, as registered expectation allowed. Relative update size is very small
(seed 5: 0.0042 -> 0.0003; seed 13: ~0.011). **No local contraction attractor.** The correct
claim remains "learned time-agnostic evidence response under bounded state scale", not
"attractor". Stability here comes from bounded accumulation plus small relative updates,
not from a contractive basin.

## What the project can now claim

Within this toy task (prefix XOR, n=12 primary / n=24 secondary, single-block looped
Transformer, 10 seeds):

1. Selective persistence — hold when evidence is absent or weak, switch when it is
   sustained — is achievable at horizons to T=512, without knowing when evidence arrives.
2. It requires two ingredients, neither sufficient alone: randomized-time migration
   training (learns how to update) and continuous control of accumulated state scale
   (keeps new information able to influence the state).
3. The original Lenz intuition survives in corrected form: sustained computation needs
   dissipation to keep state bounded, but dissipation must act on the accumulated state,
   not damp the update increment. Update damping (original Lenz) over-stabilizes;
   state projection preserves both memory and responsiveness.
4. There is still no evidence of a true contraction attractor, and seed variance is large.
   Claims beyond this task/architecture scale are not supported.

## Open items

- Training-time cap R=56 arm (running): does learning under scale control beat
  inference-only control, and does it reduce seed variance?
- Finer pulse-duration sweep to locate the evidence threshold between d=8 and permanent.
- Why some seeds (e.g. seed 1 historically) respond weakly; per-seed analysis.
- Scale-up: larger d, deeper loop, less synthetic task, before any general claim.
