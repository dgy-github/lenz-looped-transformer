# Do Looped Transformers Need Lenz's Law?

### From update damping to state-scale control: selective persistence in sustained latent computation

**Author:** dgy-github · **Status:** revised December 2026; supersedes the November 2026 revision
**Code:** [github.com/dgy-github/lenz-looped-transformer](https://github.com/dgy-github/lenz-looped-transformer)

> [!IMPORTANT]
> **Revision notice.** The first version of this write-up (v1) reported large gains. Those numbers came from
> hyperparameters tuned while looking at the test set and compared only against an untuned baseline and a learned gate.
> We later added simple baselines, tuned all methods on a separate validation set, and ran pre-registered experiments.
> The headline claims of v1 did not survive. Several subsequent hypotheses in this project also failed their
> pre-registered tests; each failure is reported where it occurred. The v1 files are kept in
> [`archive_v1/`](archive_v1/) for transparency.

---

## Abstract

Looped (recurrent-depth) Transformers reuse a weight-shared block many times per token. Unrolled far past
training depth, the hidden state drifts and accuracy collapses ("overthinking"). We asked whether a
parameter-free passive field inspired by Lenz's law — opposing changes rather than states — can fix this
better than a learned active controller. The original answer was mostly no: radial containment beat a
learned gate but lost to one-line baselines, and the magnetic/AC parts never helped. Following that thread
through torque/capture experiments, JEPA-style latent fixed-point training, and a reframing of the goal
from *stable answers* to **selective persistence** (hold when evidence is absent or weak, switch when it
is sustained), we found the binding constraint is neither oscillation nor direction drift but **relative
scale**: as the residual state accumulates (mean norm 55.8 at T=32 → 188.8 at T=128), new information's
relative influence ρ = ‖inj(x)‖/‖h‖ collapses. Two ingredients, neither sufficient alone, restore
long-horizon selective persistence on a prefix-XOR task: (1) **randomized-time migration training**,
which teaches the model to update its answer at any computation stage, and (2) **continuous per-token
state-norm capping**, an injection-blind controller that projects the accumulated state onto a norm ball
every step. Together they reach joint hold-and-switch success (median, 10 seeds) of 87.8% / 77.5% / 77.1%
for evidence injected at T=128 / 256 / 512, vs ~0% uncontrolled, passing 6 of 7 pre-registered criteria
(1 partial). Jacobian diagnostics show no contraction attractor; stability comes from bounded accumulation.
The Lenz intuition survives in corrected form: sustained computation needs dissipation to keep state
bounded, but dissipation must act on the accumulated state, not damp the update increment. A subsequent
pre-registered error-recovery study bounds the claim from the other side: maintaining the cap does **not**
rescue errors that have already stabilized inside the constraint (autonomous-recovery criterion E6 failed),
and where recovery does occur, mechanism tests exclude repair of the existing computation — contraction
opens a recomputation channel rather than unlocking the wrong state (formal verdict mixed/unresolved,
§10.2). Scale control maintains plasticity; it is not self-correction. All results are
toy scale (d=64, one block, synthetic tasks) with wide seed variance; nothing here is claimed about LLMs.

---

## 1. Motivation and setup

Looped Transformers update a hidden state with the same block at every step:

$$h^{(0)} = x,\qquad u^{(t)} = f_\theta(h^{(t)}, x),\qquad h^{(t+1)} = h^{(t)} + u^{(t)}.$$

Unrolled far beyond training depth, nothing forces $u^{(t)}$ to vanish once the answer is reached, so
$h^{(t)}$ keeps moving. A learned *active* controller (halting head, gate) is itself trained only up to
$T_{\text{train}}$ and may miscalibrate on deep out-of-distribution states. The original idea: replace
the learned judge with a passive field that, like Lenz's law, opposes changes, has no parameters, and
does nothing while the trajectory is well behaved. The project then spent most of its life discovering
that this framing was aimed at the wrong variable.

Two tasks recur throughout. **v2**: 16-node functional graphs, predict each node's sink, train
$T\in\{4,5,6\}$, test to $T=64$. **v3**: prefix-XOR with local mixing (each loop mixes only positions
$i-1,i,i+1$, so length $n$ needs ≥$n$ loops), train $n=12$, test $n=12/24/32$ to $T=96$ and beyond.
Architecture: one weight-shared pre-norm Transformer block, $d=64$, unless stated.

Recent deployed looped models vary loop count at inference time to trade compute for memory, and manage KV growth across loop passes. This work addresses an orthogonal axis: when the same state is updated continuously for hundreds of steps, the accumulated state norm grows until relative updates vanish and new evidence can no longer move the state. We show that continuously projecting the accumulated state to a fixed norm (cap56), rather than damping the update itself, restores long-horizon selective persistence (joint success median 77.1% at T=512 vs. 0% uncontrolled), while one-shot rescaling collapses as the norm re-accumulates. Loop count controls depth; state scale controls whether new information still registers during sustained execution.

## 2. The original Lenz field and what went wrong in v1

With $r^{(t)} = h^{(t)} - x$, the field split $u^{(t)}$ into radial/tangential parts and braked outward
motion beyond radius $0.85R$ (factors $e^{-3.5\xi^2}$, $e^{-1.8\xi^2}$), plus AC eddy damping with
skew-symmetric steering that fired only when consecutive steps reversed direction. v1 reported large wins;
they came from test-set tuning without simple baselines. The fix: equal tuning budgets on a validation
split, added norm clipping / step decay / longer-training baselines, pre-registered criteria, negative
results kept. (Formal claims in v1 were also overstated: the eddy term can increase $\|u\|$; we claim no
guarantees beyond elementary facts.)

## 3. v2/v3: passive beats learned; magnetic parts do not help

**v2 graph task** (3 seeds, accuracy at $T=64$): standard 66.9%, learned gate 71.0%, norm clip 25.3%,
step decay **98.5%**, longer training loops **98.6%**, Lenz radial 95.1%, Lenz full 94.9%. The AC part
fired on ~0.4% of steps. The failure mode is one-directional drift, not oscillation; higher effective
rank did not imply higher accuracy.

**v3 prefix-XOR** (pre-registered, score = mean whole-sequence accuracy): standard 0.438 ± 0.125,
learned gate 0.342, longer training 0.217, step decay 0.394, **Lenz radial 0.587 ± 0.082**, Lenz full
0.463. Pre-registered C1 (significant win) **failed** on seed variance; C2 (AC part helps) **failed** —
in this task reversals *are* the computation (parity flips), so damping them hurts. What survived:
a passive constraint beats a learned judge. What did not: eddy damping, steering, rank⇒accuracy,
beating simple baselines in general.

## 4. Torque and capture: knowing when to stop beats circulating

THEORY.md proposed answers stored as conserved circulation ("storage ring"). Tested directly: rotating
the converged state by a fixed angle per step after computation preserved v2 accuracy at 99.99% with norm
760 → 67.5, but the angle was not special (90°–144° all worked), rotation from t=0 destroyed computation
(4.65%), and under step noise torque fell below baseline. The informative control was
`null_rot_dec_zero` — freeze the decision subspace — which matched torque clean and beat it under noise
(74.8%). A per-token direction-lock **capture trigger** could detect convergence without knowing training
depth, but capture+**halt** decisively beat capture+torque (v2: 99.99% vs 95.6%; v3: 0.538 vs ~0.283).
Verdict: the valuable component was detecting *when to stop*, not circulation. Storage-ring route
rejected in favor of dissipation. (One v2 ablation was contaminated by unequal trigger hyperparameters;
v3 used matched triggers and halt still won. See REVIEW_torque_capture.md.)

## 5. JEPA fixed-point training: raising the ceiling

Inference-only halting saturated the frozen backbone (capture-halt 0.587 vs oracle ceiling 0.590 on v3).
Training-time latent consistency — unroll K=4 extra unsupervised steps and pull the normalized state
toward a stop-gradient target, with latent noise during training — raised the ceiling itself:
`jepa_fp_noisy` raw 0.781 ± 0.150 (+halt 0.811), ever-solved n=32 0.896 vs baseline 0.340. Ablations:
extra supervised steps alone were much weaker (0.505); a predictor MLP absorbed the drift and hurt;
training noise was load-bearing (without it the model learned a brittle rotating orbit and collapsed on
v2). Division of labor: JEPA-noisy builds the backbone, radial containment helps under strong external
noise on v2 but hurts v3, capture+halt provides exit. Still 3 seeds; J1 passed >1σ, not >2σ.

## 6. Selective persistence: stability without plasticity

The goal was then reframed. Keeping the correct answer is not enough; a model in sustained computation
must **hold when it should hold and change when it should change**. Pre-registered diagnostics
(PREREG_selective_persistence.md, SELECTIVE_PROTOCOL.md) flipped one input bit after convergence:

- **Phase A:** `jepa_fp_noisy` essentially cannot switch — paired switches 2/1164 at n=24, no escape
  plateau, Jacobian norms 1.55–2.80. It is an advanced halt, not an attractor, and its basin is
  indiscriminate.
- **Phase B:** fixed-schedule migration training destroyed length extrapolation (hold at n=24 collapsed
  to 0.006–0.023); `migration_only` switch 0.403 did not count because it never converged first.
  The n=12 pilot showed switching only at the trained stage (inject t=14: strict 378–445/512;
  t=32: 0/512) — a fixed-stage policy, not evidence response.

## 7. Randomized-time migration

Promoting `randomized_time_only` to the primary arm (PREREG_randomized_time_only.md): n=12 fixed,
migration time sampled from {8,…,44}, randomized pulse durations, K_mig=24 post-evidence window,
10 seeds, fixed post-injection budget Δ=44, injection times split into trained / interpolation /
extrapolation {52, 64, 96, 128}. This produced genuine time-agnostic switching at short horizons —
and it still died at long horizons: at T=128 injection, switch 8.85%, hold 39.53%, joint 4.08%.
Learning *how* to update was not the remaining bottleneck.

## 8. Late interventions: the relative-scale discovery

On existing checkpoints at T=128 (LATE128_RESULTS.md), no retraining:

| Intervention | Switch % | Hold % | Joint % |
| :--- | :---: | :---: | :---: |
| none | 8.85 | 39.53 | 4.08 |
| Lenz full R=80 / R=160 | 2.66 / 6.89 | 87.85 / 48.42 | 2.09 / 3.63 |
| input gain ×2 / ×4 | 23.42 / 39.28 | 73.18 / 77.29 | 20.00 / 33.01 |
| restore T=32 norm (188.8→55.8) | 69.88 | 74.82 | 60.94 |
| one-time h×0.5 / h×0.25 | 41.66 / 74.88 | 64.32 / 80.92 | 35.06 / 62.19 |

Amplifying input and shrinking state — opposite interventions — both monotonically restore switching,
supporting the relative-scale hypothesis ρ = ‖inj(x)‖/‖h‖ from both ends. Hold *improves* as state
shrinks: norm growth is pathology, not the source of stability; state direction is largely intact, scale
is what breaks. Original Lenz damping acts on the increment $u_t$, further shrinking the numerator when
ρ is already too small (R=80: hold 87.9%, switch 2.7% — textbook over-stabilization). The effective
intervention acts on the accumulated state $h$ itself. Caveats at the time: α=0.25 was exploratory;
seed variance large; complementarity confounded by other models' larger early norms; best scaling used
the known injection moment.

## 9. Continuous scale control: adjudication

Pre-registered (PREREG_continuous_scale_control.md, frozen with SHA-256): per-step per-token cap
$h \leftarrow h \cdot \min(1, R/\|h\|)$, R ∈ {40, 56, 80, 112}, active from step 0, controller blind to
injection time; injection at T=128/256/512, Δ=44; 760 inference results, 76 combinations, 10 seeds;
joint success headline, medians primary. Full data: CONTINUOUS_DATA.md; verdict:
CONTINUOUS_ADJUDICATION.md.

| Criterion | Requirement | Observed | Verdict |
| :--- | :--- | :--- | :--- |
| C1 long-run joint | ≥50% @256, ≥40% @512 | cap56 77.5% / 77.1% (raw 0/0) | **Pass** |
| C2 no oracle | within 15 pts of oracle α=0.25 @128 | cap56 87.8% vs oracle 73.4% | **Pass** (exceeds) |
| C3 hold preserved | hold @512 ≥ raw and ≥60% | 92.3% vs 0.7% | **Pass** |
| C4 scale not timing | cap/periodic/oracle within 15 pts | periodic 65.1%, gap 22.7 | **Partial** |
| C5 complementarity | equal-norm: primary ≥40%, others <15% | 56.8% vs ≤0.8% | **Pass** |
| C6 α confirmation | α=0.25 within 10 pts of sweep max | plateau 0.125–0.375 | **Pass** |
| C7 selectivity | pulse d≤2 false-switch ≤10%, monotone | d≤8: 0%; permanent 77.5% | **Pass**, threshold extreme |

Key readings. **Trigger solved in this setting:** injection-blind continuous control beats oracle scaling
at the known moment, because it also keeps the pre-injection state plastic; oracle one-time scaling
collapses by T=256 (re-accumulation). **R has an interior optimum** (joint @128: cap40 52.9%, cap56
87.8%, cap80 57.2%, cap112 23.1%); R=56 matches the natural T=32 norm. **C4 partial:** achieved scale
explains most of the effect, but continuous enforcement beats intermittent (periodic rescaling depends on
injection phase). **Complementarity deconfounded:** scaling all families to the same absolute norm 56
restores only the migration-trained model; fixed-schedule recovers partially under cap (joint 17.8% @256),
JEPA/CE do not recover. Scale control unlocks a learned capability; it does not create one.
**Cross-length:** n=24 cap56 joint 78.8/69.3/67.0% at T=128/256/512, hold ≥82%.
**No attractor:** Jacobian raw/centered medians 3.3–3.5 at T=128/256/512 (best and median seeds), far
above the 0.95 contraction line; relative updates are tiny. Stability = bounded accumulation + small
relative updates, not a contractive basin.

## 10. Revised conclusion

Within this toy task, selective persistence to T=512 is achievable and requires two ingredients, neither
sufficient alone: randomized-time migration training (learns how to update) and continuous control of
accumulated state scale (keeps new information able to influence the state). The original Lenz intuition
survives in corrected form: **sustained computation needs dissipation to keep the state bounded, but
dissipation must act on the accumulated state, not damp the update increment.** Update damping
over-stabilizes; state projection preserves memory and responsiveness together — closer, in fact, to
physical dissipation: bounded energy without weakened response to external drive.

The error-recovery study (§10.2) sharpens this conclusion in a limiting direction. Continuous capping
*maintains* plasticity — new evidence can still move a state that has been running for hundreds of steps —
but it does not *restore* a state that is already stably wrong inside the constraint: maintaining cap56
gave no registered recovery gain on such errors (E6 failed), and the recovery that stronger contraction
or new evidence produces is recomputation, not repair of the existing computation. Prevention and cure
are different claims, and only prevention is supported. An error stabilized under the constraint appears
to need stronger contraction to trigger recomputation, or fresh evidence; that trigger is the next
experiment, not a result claimed here.

## 10.1. When should the model learn the norm constraint?

With evidence changed after 512 loops, **soft training followed by a hard inference cap**
reached **99.90% median joint success** at the training length (12) and **92.19%**
at twice that length (24). Delayed projection scored slightly higher at length 24
(92.97%), with more variation across seeds. All four groups used the same inference cap.
The ten seeds and historical controls were previously examined, so this follow-up is exploratory.

[English and Chinese report](CAP_SCHEDULE.md) · [Counts by seed](cap_schedule_counts.csv) · [Protocol](PREREG_cap_schedule.md)

## 10.2. Error recovery: contraction opens recomputation, it does not repair

The results above are about prevention: keep the state at a plastic scale and new evidence can still
move it. A separate pre-registered study asked the cure question. Starting from an identical, stably
wrong hidden state (wrong for ≥8 steps), fork the trajectory under different constraints with fixed
input, and ask (i) whether scale control helps the state re-enter the correct basin, and (ii) whether
any recovery is *correction of the existing computation* or *restart through scale contraction*
(PREREG_error_recovery.md, frozen 2026-12-21, with a 2048-sequence natural-error pool per seed and a
512-sequence perturbation pool; full adjudication in ERROR_RECOVERY_RESULTS.md). Seven arms
(none / cap40 / cap56 / cap80 / cap112 / original Lenz R=80 / oracle one-time rescale) were forked
from the same archived states, under two input conditions adjudicated separately: self-recovery
(fixed old input) and correctability (new evidence). Natural-drift and perturbation errors were never
pooled. The headline result is negative.

**Autonomous recovery failed (E6).** Only natural-drift errors collected under cap56 itself
(drift56) in the self-recovery condition can support an autonomous-correction claim, and that cell
failed every registered criterion at both lengths: paired gain of cap56 over no constraint was
3.34 percentage points at n=12 and 8.73 points at n=24 (E1 line: ≥20), recovery rate was about
three in ten (32.07% / 30.77%; E2 line: ≥50%), and relapse was 34.57% / 54.21% (E3 line: ≤20%).
By the pre-registered selection-bias clause, this licenses only the narrower statement: maintaining
cap56 has no registered recovery effect on cap56-resistant errors — errors that stabilized *despite*
the constraint. It does not show scale control can never assist recovery, and the other strata show
it can: errors collected under the looser cap80 (drift80) passed E1–E3 in both input conditions
(e.g. n=12 self-recovery: gain 76.77 points, recovery 85.60%, relapse 11.99%), but there the fork-time
projection to cap56 is itself part of the treatment, so those cells cannot support E6. The pattern
across strata is "correctable by new evidence or by stronger contraction, not autonomously
self-correcting under the maintained constraint." One registered ordering also failed on a technical
segment: E4 required recovery(none) ≤ recovery(lenz80) < recovery(cap56), and in all four
self-recovery cells lenz80 recovered slightly *less* than no constraint (e.g. 12.21% vs 14.84% at
n=12/drift80/self), while remaining far below cap56 (85.60%). The substantive direction — update
damping is much weaker than state projection — holds; the frozen ordering does not.

**Mechanism: correction is excluded; the formal verdict is mixed.** Six cells passed E1 and entered
the mechanism sub-study (M1 information ablation, M2 recovery time vs fresh computation, M3 linear
probe; correction vs restart required M1 and M2 to agree). M1 pointed to restart in all six cells:
cap56 minus scramble (random orthogonal rotation of the wrong state, norm preserved, direction
destroyed) was only −4.30 to +8.16 percentage points, far from the ≥20-point correction line and
inside the ≤10-point restart band; in two cells scrambling was slightly *better* than keeping the
original direction, and shuffling token states recovered to near cap56 levels. The retained direction
of the wrong state is not load-bearing. M2 pointed away from correction in all six cells: recovery
took 1.07–2.17× as long as fresh recomputation from the input anchor (correction predicted ≤0.5×),
and reset recovered at ~100% in every cell, faster and more completely than keeping the wrong state.
Only one cell fell inside the registered restart band (0.8–1.25×); the other five were slower than
pure restart predicts, so by the frozen rule the formal verdict is **mixed/unresolved** (one cell
restart, five mixed) and we do not claim "restart" as the adjudicated result. What the evidence does
exclude is correction: recovery is not faster than recomputation, and it does not depend on the wrong
state's direction. M3 adds a nuance: a linear probe reads the correct answer from the wrong state at
84.85–92.83% accuracy (chance 50%), so the information is present but behaviorally inaccessible —
and, per M1, the recovery process does not use it. The accurate summary is that contraction opens a
recomputation channel: it returns the state to a plastic scale at which the input anchor re-drives
the computation, with the wrong state's residue acting as drag rather than as a substrate to repair.

**Exploratory observations (not registered criteria).** In the drift56/self cell at n=12, tightening
to cap40 recovered 64.21% versus cap56's 32.07%, suggesting stronger contraction can trigger the
recomputation that maintaining cap56 cannot. Oracle one-time rescaling recovered 95.63% but relapsed
77.71% (durable recovery only 21.31%): one-time contraction enters the correct region but cannot hold
it, which is the mirror image of §9 — continuous constraint's value is preventing relapse and
maintaining plasticity, not entering the region. Whether a detected-stable-error trigger that
temporarily tightens the cap recovers durably is the natural next pre-registration; it is not tested
here.

[Full report](ERROR_RECOVERY_RESULTS.md) · [Pre-registration](PREREG_error_recovery.md) ·
[Supplement](SUPPLEMENT_error_recovery_2048.md) · [Seed data](ERROR_RECOVERY_RESULTS.csv) ·
[Norm trajectories n=12](RECOVERY_NORMS_n12.svg) · [n=24](RECOVERY_NORMS_n24.svg)

## 11. Relation to existing scale-control mechanisms

Several established mechanisms control activation scale, and it is worth stating precisely how the
controller studied here differs from each — in *what* it acts on, *when* it acts, and *what success
means*. We have not benchmarked these head-to-head in our setting (§12); the distinctions below are
mechanistic, not claims of superiority.

**Normalization (LayerNorm / RMSNorm, pre-norm residuals)** (Ba et al. 2016; Zhang & Sennrich 2019).
Normalization rescales the *input to each sublayer*, keeping the branch computation well-conditioned,
but in a pre-norm residual stream the accumulated state $h$ itself is never projected: its norm is
free to grow with depth or loop count, and empirically here it does (55.8 at $T=32$ → 188.8 at
$T=128$) despite a pre-norm block. Our cap acts on the accumulated state itself, after every update.
The two are complementary rather than substitutes: normalization conditions each update; state
projection bounds what the updates accumulate into. Whether an architecture that normalizes the
residual stream directly (e.g. post-norm variants at matched quality) removes the relative-scale
pathology is an open empirical question we flag rather than assume away.

**Depth-scaling prescriptions (DeepNorm, μP, residual-branch scaling)** (Wang et al. 2022;
μP [TODO: verify citation]). These scale the *increment* — down-weighting each residual branch as
depth grows — so that total accumulation stays bounded at the *trained* depth. That is the right
tool when depth is fixed at training time. Our setting differs in that the loop count at inference
exceeds anything trained, and the evidence that must influence the state arrives *after*
accumulation. Increment damping, applied at inference, is exactly the original Lenz intervention,
and it over-stabilizes: hold 87.9%, switch 2.7% (§8). Damping the update and projecting the state
are algebraically similar and functionally opposite here, because only the former also shrinks the
new information's contribution.

**Weight decay and parameter regularization.** These act on parameters during training, shaping
the function $f_\theta$, not the trajectory $h^{(t)}$ at inference. They cannot respond to how long
a particular state has been accumulating, and in a weight-shared loop the same parameters serve
every step, so there is no per-step parameter to decay.

**State decay in SSMs and gated recurrence** (selective SSMs [TODO: verify citation]). Selective
state-space models and gated RNNs decay the state multiplicatively,
$h \leftarrow \alpha_t h + \text{input}$, with $\alpha_t$ learned and input-dependent. This is
the closest relative: it also acts on the accumulated state. Two differences remain. First, decay
is *forgetting* — it attenuates old content toward zero, trading memory for responsiveness —
whereas norm capping is direction-preserving projection: it removes only excess scale, and hold
accuracy *improved* as scale shrank (§8), suggesting the content was intact and only its scale was
pathological. Second, the decay gate is learned within the training horizon; our controller is
parameter-free and injection-blind, which is what lets it extrapolate to $T=512$ without
recalibration — at the cost of the expressiveness a learned gate could offer inside its horizon.
A learned, scale-aware gate trained with randomized horizons is a natural successor experiment.

**Halting and equilibrium methods (ACT, PonderNet, Deep Equilibrium Models).** These answer
*when to stop* or *what fixed point to converge to*. Selective persistence asks a different
question: a state that must keep running, hold its answer under weak evidence, and revise it under
sustained evidence. Our Jacobian diagnostics (§9) show no contraction attractor, so the stability
we observe is not equilibrium convergence; and capture+halt (§4), while effective at stopping,
cannot switch at all (§6). Halting and scale control address orthogonal failure modes.

In short: existing mechanisms condition the update, scale the increment for a known depth,
regularize parameters, forget old state, or decide when to stop. None of them bounds the
accumulated state's scale, direction-preservingly and without learned parameters, so that new
evidence retains a fixed relative influence $\rho = \|\mathrm{inj}(x)\|/\|h\|$ over unbounded
sustained computation. That specific gap — and the joint hold-and-switch criterion that exposes
it — is the contribution claimed here, at toy scale.

## 12. Limitations and open items

- Toy scale only: d=64, one block, prefix-XOR/graph synthetic tasks. No claim about LLMs or reasoning loops.
- Wide seed variance throughout (cap56 joint IQR at T=512: [51, 92]; some seeds respond weakly).
- Pulse selectivity threshold unlocalized between d=8 and permanent; may be excessive inertia.
- R=56 is empirical; how optimal R scales with d, depth, task is unknown. Relation to LayerNorm residual
  scaling, DeepNorm, μP, weight decay, and SSM state decay not yet benchmarked head-to-head.
- Applying the hard cap throughout training gave a median joint success of 2.64% at n=12, T=512. The effect depends on the schedule.
- Next: finer pulse sweep, weak-seed analysis, a second task family, larger d/depth, baseline comparisons.
- Error recovery (§10.2) is bounded by its selection design: drift56 errors are by construction
  cap56-resistant, several strata have few seeds with eligible errors (4–10), and the mechanism verdict
  is formally mixed/unresolved, not restart. No autonomous self-correction is claimed.
- Next: finer pulse sweep, weak-seed analysis, a second task family, larger d/depth, baseline comparisons,
  and a pre-registered triggered-tightening (cap40) recovery test.

## Reproducibility

```bash
pip install -r requirements.txt
python run_rigorous.py                        # v2
python run_v3.py all --lenz_grid 40,80,160    # v3
python run_torque.py && python run_capture_torque.py
python run_jepa_v3.py
python selective_train.py && python selective_diagnostics.py && python selective_report.py
python selective_migration.py
python randomized_train.py
python time_only_train.py && python time_only_eval.py
python late128.py && python late128_scale.py
python continuous_scale.py && python continuous_report.py
python continuous_train.py                    # always-projected training control
python cap_trajectory.py                      # trajectories for both controls
python cap_schedule.py --smoke
python cap_schedule.py && python cap_schedule_report.py
python recovery2048_run.py && python recovery2048_probe.py && python recovery2048_report.py  # error recovery (§10.2)
python verify_recovery2048.py
```

Large result JSONs (e.g. results_time_only.json ~28 MB), the error-recovery state traces
(error_recovery_traces.json.gz ~43 MB) and fork checkpoints are excluded from git and
regenerated by scripts. Pre-registrations and result reports are in the repo root.

## References

- Ba, Kiros & Hinton (2016). *Layer Normalization*. arXiv:1607.06450.
- Zhang & Sennrich (2019). *Root Mean Square Layer Normalization*. NeurIPS. arXiv:1910.07467.
- Wang et al. (2022). *DeepNet: Scaling Transformers to 1,000 Layers*. arXiv:2203.00555.
- Dehghani et al. (2018). *Universal Transformers*. ICLR 2019.
- Graves (2016). *Adaptive Computation Time for Recurrent Neural Networks*. arXiv:1603.08983.
- Banino et al. (2021). *PonderNet: Learning to Ponder*. arXiv:2107.05407.
- Bai, Kolter & Koltun (2019). *Deep Equilibrium Models*. NeurIPS.
- Bansal et al. (2022). *End-to-end Algorithm Synthesis with Recurrent Networks*. NeurIPS.
- Giannou et al. (2023). *Looped Transformers as Programmable Computers*. ICML.
- Geiping et al. (2025). *Scaling up Test-Time Compute with Latent Reasoning*. arXiv:2502.05171.
- Roy & Vetterli (2007). *The Effective Rank: A Measure of Effective Dimensionality*. EUSIPCO.
