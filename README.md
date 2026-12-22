# Do Looped Transformers Need Lenz's Law?

[English](README.md) · [简体中文](README.zh-CN.md)

**Short answer: the intuition survived, the mechanism did not.** Sustained computation in a
looped Transformer does need dissipation to keep the hidden state bounded — but the dissipation
must act on the **accumulated state**, not damp the **update increment**. Damping updates
(the original Lenz design) over-stabilizes and kills responsiveness. Projecting the state onto
a norm ball preserves both memory and plasticity.

## When should the model learn the norm constraint?

With evidence changed after 512 loops, **soft training followed by a hard inference cap**
reached **99.90% median joint success** at the training length (12) and **92.19%**
at twice that length (24). Delayed projection scored slightly higher at length 24
(92.97%), with more variation across seeds. All four groups used the same inference cap.
The ten seeds and historical controls were previously examined, so this follow-up is exploratory.

[English and Chinese report](CAP_SCHEDULE.md) · [Counts by seed](cap_schedule_counts.csv) · [Protocol](PREREG_cap_schedule.md)

## Earlier inference-only results

On a prefix-XOR task with local mixing (one weight-shared pre-norm block, d=64), a model trained
with **randomized-time migration** (evidence flips at random computation stages) plus a
**continuous per-token state-norm cap** (R=56, active from step 0, blind to when evidence arrives)
achieves **selective persistence** at horizons far beyond training:

| Evidence injected at | Joint success (median, 10 seeds) | Hold rate | No control (joint / hold) |
| :---: | :---: | :---: | :---: |
| T=128 | 87.8% | 95.1% | 1.1% / 43.2% |
| T=256 | 77.5% | 93.5% | 0.0% / 4.8% |
| T=512 | 77.1% | 92.3% | 0.0% / 0.7% |

*Joint success* = the same sample is originally correct, stays correct if the input is unchanged,
and stably switches to the new answer after one input bit flips (fixed 44-step post-injection budget).
At extrapolated length n=24 (trained on n=12), cap56 joint success is still 67.0% at T=512.
Neither ingredient works alone: scale control does not restore switching in models that never
learned migration (joint ≤0.6%), and migration training without scale control collapses by T=256.

Pre-registered adjudication: **6 of 7 criteria passed, 1 partial** (periodic rescaling underperforms
continuous capping). Full verdict: [CONTINUOUS_ADJUDICATION.md](CONTINUOUS_ADJUDICATION.md).

> [!IMPORTANT]
> **Revision history, kept honest.** v1 claimed large wins from test-set tuning without simple
> baselines; those claims were retracted after rigorous re-evaluation. Several later hypotheses
> also failed pre-registered tests (AC eddy damping, torque/storage-ring circulation, JEPA-only
> switching, fixed-schedule migration). Negative results are reported throughout, not buried.
> Full arc: [PAPER.md](PAPER.md). v1 files: [`archive_v1/`](archive_v1/).

## The arc in one screen

1. **v2/v3 — passive beats learned, magnetic parts don't help.** Lenz radial containment (95.1%)
   beat an untreated loop (66.9%) and a learned gate (71.0%) on a graph task but lost to one-line
   step decay (98.5%). On prefix-XOR length extrapolation it had the best mean (0.587 vs 0.438)
   but failed pre-registered significance; AC eddy damping made things worse.
2. **Torque/capture — knowing when to stop beats circulating.** Rotating the converged state
   preserved answers only if started after computation; a direction-lock capture trigger + halt
   beat capture + torque decisively. No storage ring.
3. **JEPA fixed-point training — raise the ceiling.** Latent consistency over extra unsupervised
   steps (with training noise) lifted raw extrapolation (0.445 → 0.781) and oracle ceiling
   (ever-solved at n=32: 0.340 → 0.896). But the model still could not *change* its answer.
4. **Selective persistence, Phase A/B — stability without plasticity.** The JEPA model switched
   on 2/1164 paired trials. Fixed-schedule migration training destroyed length extrapolation;
   switching worked only at the trained stage (t=14: ~80% strict; t=32: 0%).
5. **Randomized-time migration — learn to update at any stage.** Randomizing migration time
   produced time-agnostic switching at short horizons, but it still died by T=128 (8.9%).
6. **Late interventions — the relative-scale discovery.** At T=128, amplifying input (×4 → 39%)
   or shrinking state (h×0.25 → 75%) restored switching, and hold *improved* with shrinking
   (39.5% → 80.9%). State norm had grown 55.8 (T=32) → 188.8 (T=128), diluting new information:
   ρ = ‖inj(x)‖/‖h‖ collapses as the residual accumulates.
7. **Continuous scale control — the fix.** A per-step norm cap on h, blind to injection timing,
   beats even oracle scaling at the known injection moment, and holds to T=512 (table above).

8. **Training schedule.** Both delayed projection and soft penalties improved paired joint success at T=512. See the [schedule comparison](CAP_SCHEDULE.md).
9. **Error recovery — prevention is not cure.** Forking identical stably-wrong states under different
   constraints (pre-registered, 2048-sequence natural pool): maintaining cap56 does **not** rescue
   errors that stabilized inside the constraint (autonomous-recovery criterion E6 failed; gain
   3.34/8.73 points at n=12/24 vs a 20-point line, recovery ~30%, relapse 34.57%/54.21%). Where
   recovery does occur (looser-cap errors, new evidence, stronger contraction), mechanism tests
   exclude repair of the existing computation: scrambling the wrong state's direction costs nothing
   (cap56−scramble −4.30 to +8.16 points, six cells), recovery is slower than fresh recomputation
   (1.07–2.17×), and a probe reads the answer from the wrong state (84.85–92.83%) without the
   recovery using it. Formal verdict mixed/unresolved; contraction opens a recomputation channel,
   it does not unlock the wrong state. Exploratory: cap40 recovered 64.21% where cap56 recovered
   32.07%; one-time oracle rescaling recovered 95.63% but relapsed 77.71%.
   Full adjudication: [ERROR_RECOVERY_RESULTS.md](ERROR_RECOVERY_RESULTS.md).

## What is and is not claimed

- ✅ Within this toy task: selective persistence (hold under absent/weak evidence, switch under
  sustained evidence) to T=512, requiring both randomized-time migration training and continuous
  state-scale control. Jacobian diagnostics show **no contraction attractor** (spectral norm ≈3.3–3.5);
  stability comes from bounded accumulation, not a contractive basin.
- ❌ No autonomous self-correction: scale control maintains plasticity but does not rescue errors
  already stabilized inside the constraint (E6 failed, §10.2 of PAPER.md).
- ❌ Nothing about LLM scale. d=64, one block, synthetic task, wide seed variance
  (cap56 joint IQR at T=512: [51, 92]). Pulse selectivity threshold is extreme (d≤8: no switch;
  only permanent evidence switches) and not yet localized.

## Documents

- [PAPER.md](PAPER.md) — full write-up including retractions and negative results
- [THEORY.md](THEORY.md) — storage-ring theory (largely superseded; kept for the record)
- Pre-registrations: [PREREG_v3.md](PREREG_v3.md), [PREREG_torque.md](PREREG_torque.md),
  [PREREG_capture.md](PREREG_capture.md), [PREREG_jepa.md](PREREG_jepa.md),
  [PREREG_selective_persistence.md](PREREG_selective_persistence.md),
  [PREREG_randomized_time_only.md](PREREG_randomized_time_only.md),
  [PREREG_continuous_scale_control.md](PREREG_continuous_scale_control.md) (frozen, SHA-256 in repo),
  [PREREG_error_recovery.md](PREREG_error_recovery.md) (frozen)
- Results: [SELECTIVE_A_RESULTS.md](SELECTIVE_A_RESULTS.md), [SELECTIVE_B_RESULTS.md](SELECTIVE_B_RESULTS.md),
  [TIME_ONLY_RESULTS.md](TIME_ONLY_RESULTS.md), [LATE128_RESULTS.md](LATE128_RESULTS.md),
  [CONTINUOUS_DATA.md](CONTINUOUS_DATA.md), [CONTINUOUS_ADJUDICATION.md](CONTINUOUS_ADJUDICATION.md),
  [REVIEW_torque_capture.md](REVIEW_torque_capture.md),
  [ERROR_RECOVERY_RESULTS.md](ERROR_RECOVERY_RESULTS.md)

## Reproduce

```bash
pip install -r requirements.txt
python run_rigorous.py                        # v2 graph task
python run_v3.py all --lenz_grid 40,80,160    # v3 prefix-XOR
python run_torque.py && python run_capture_torque.py
python run_jepa_v3.py                         # JEPA fixed-point
python selective_train.py && python selective_diagnostics.py && python selective_report.py
python selective_migration.py                 # Phase B migration (fixed schedule)
python randomized_train.py                    # seed checkpoints reused below
python time_only_train.py && python time_only_eval.py   # randomized-time migration, 10 seeds
python late128.py && python late128_scale.py  # late interventions at T=128
python continuous_scale.py && python continuous_report.py  # scale control + adjudication data
python continuous_train.py                    # always-projected training control
python cap_trajectory.py                      # trajectories for both controls
python cap_schedule.py --smoke
python cap_schedule.py && python cap_schedule_report.py
python recovery2048_run.py && python recovery2048_probe.py && python recovery2048_report.py
python verify_recovery2048.py
```

Large result files (e.g. `results_time_only.json`, ~28 MB;
`error_recovery_traces.json.gz`, ~43 MB) and new checkpoints are local;
scripts regenerate them. Training uses checkpoint-every-100-steps with resume.
