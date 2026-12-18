# Storage-Ring Reasoning: A Theoretical Framework for Stable Deep Loops

> [!NOTE]
> **Status: theoretical proposal, not yet tested.** This document grew out of the experiments in [PAPER.md](PAPER.md),
> which showed that the original "Lenz / magnetic field" design did not hold up as stated. Everything below is a
> hypothesis with explicit, falsifiable predictions (Section 9). Parameter values in Section 7 are starting points borrowed
> from accelerator and plasma engineering, not values validated in neural networks.

---

## 1. What any theory must explain

From the v2 (graph) and v3 (prefix-XOR) experiments:

1. Unrolling a looped Transformer far past its training depth causes drift and accuracy loss.
2. A parameter-free, time-invariant constraint beats a learned active gate.
3. Braking by **time** (step decay) fails when the required depth varies; braking by **state** (radial containment) does not.
4. Damping every local direction reversal hurts, because some reversals are the computation itself (parity flips).
5. A norm-preserving rotation alone does not stop drift. In one ablation, the hidden state orbited stably on a sphere,
   kept high effective rank (~14.3), and accuracy still fell to 28.6%: the readout read the instantaneous position,
   and the orbit crossed decision boundaries.

## 2. The core tension: conservation vs. convergence

**Liouville's theorem:** a conservative (energy-preserving) system preserves phase-space volume, so it has no attractors.
It can never "settle" on an answer; it keeps moving forever.

So there are two self-consistent options:

| | A. Constant field + dissipation | B. Constant field + conserved circulation |
| :--- | :--- | :--- |
| Particle energy | Lost; the state stops | Conserved; the state keeps moving |
| Answer is | Which valley the state stops in | Which closed orbit the state circulates in |
| Physical prototype | Ball with friction rolling into a valley | Persistent current in a superconducting ring |
| Main risk | Braking before the computation finishes | Orbit crossing into another answer's region |

This framework takes **option B**, plus a single dissipative event at capture (Section 3).

Key observation: Liouville forbids convergence to a point, but it **does not forbid staying confined inside a tube forever**.
The answer does not need to be a point; it can be a stable orbit.

## 3. The framework: compute → capture → store → (transfer)

The physical prototype is a particle accelerator **storage ring**: magnets confine particles inside a vacuum pipe,
where they circulate for hours with negligible energy loss and without hitting the wall.

$$\underbrace{\text{Compute}}_{\text{Transformer block moves the state toward the right pipe}} \;\rightarrow\; \underbrace{\text{Capture}}_{\text{one-time Lenz brake}} \;\rightarrow\; \underbrace{\text{Store}}_{\text{conservative circulation inside a pipe}} \;\rightarrow\; \underbrace{\text{Transfer (optional)}}_{\text{controlled switch to another pipe}}$$

| Phase | Accelerator analogue | Role in reasoning |
| :--- | :--- | :--- |
| Compute | RF cavities | The Transformer block does the actual reasoning |
| Capture | Injection kicker / damping | Lock the state into the chosen answer's pipe |
| Store | Dipoles (bending) + quadrupoles (focusing) | Keep the answer stable for any number of extra loops |
| Transfer | Extraction kicker | Change the answer deliberately, not by drifting |

**Why capture needs dissipation.** In a static conservative field, any trajectory that can enter a region can also leave it
(time-reversal symmetry). Real accelerators solve injection with a time-varying kicker or with damping. Here, the Lenz
brake from the original design is used **only at the capture moment**, then switched off. The field itself stays constant.

## 4. Mathematical definition

For each answer $c$, define a closed pipe with centre line $\gamma_c(s)$, $s \in [0, L)$, and radius $a$. Near a pipe, write
the hidden state as

$$h = \gamma_c(s) + \delta, \qquad \delta \perp \gamma_c'(s).$$

**Storage dynamics** (per loop iteration):

$$s^{(t+1)} = s^{(t)} + \omega \qquad \text{(circulation along the pipe, constant speed)}$$

$$\delta^{(t+1)} = \mathbf{R}(\mu)\,\delta^{(t)} \qquad \text{(transverse oscillation, amplitude conserved)}$$

where $\mathbf{R}(\mu)$ rotates the transverse phase space by $\mu$ per loop. The transverse amplitude $J$ is invariant
(analogue of the Courant–Snyder invariant).

**Readout** reads only which pipe the state is in, not where on the pipe:

$$\hat c = \arg\min_c \operatorname{dist}\big(h, \gamma_c\big).$$

This is the piece that was missing in the failed rotation ablation (Section 1, item 5).

**No-crossing condition.** Borrowing accelerator terms, *emittance* is the transverse region the oscillation occupies, and
*acceptance* is the largest amplitude the pipe can hold:

$$\text{emittance} < \text{acceptance} \le \tfrac{1}{2}\,d_{\min},$$

where $d_{\min}$ is the minimum distance between pipe centre lines. If this holds, a perturbation that does not push the
amplitude past the pipe radius **cannot** change the answer. In 3 or more dimensions, generic closed curves do not intersect,
so a high-dimensional latent space can hold many disjoint pipes.

## 5. The scaffold: embedding pipes into a trained model

The pipes do not have to be learned from scratch. They can be installed into a trained model as a fixed scaffold,
the way positional encodings are a fixed scaffold inside a Transformer.

**Where the pipe positions come from.** *Neural collapse* (Papyan, Han & Donoho, 2020): late in training, class features
cluster around class means that spread out into a maximally separated symmetric configuration (a simplex ETF). Related
tendencies have been reported in language models (Wu & Papyan, 2024). Hoffer et al. (2018) showed that a classifier head
fixed in advance to such a configuration performs about as well as a learned one. So the output layer (unembedding vectors)
of a trained model already marks well-separated answer locations, which can serve as pipe centres.

**Each loop iteration is one lattice cell.** A storage ring is a sequence of identical magnet cells; a looped Transformer is
a sequence of identical iterations. The Transformer block plays the RF cavity, the scaffold plays the magnets.

**The scaffold acts only in the decision subspace.** Let $P$ project onto the subspace spanned by the output vectors:

$$h \leftarrow h + u^{(t)}, \qquad z = P h, \quad z_\perp = h - z, \qquad h \leftarrow \mathcal{S}(z) + z_\perp,$$

where $\mathcal{S}$ applies capture, focusing, and circulation. The orthogonal complement $z_\perp$ is untouched, so the
Transformer keeps computing freely there. The scaffold is almost inactive while the state is far from every pipe; capture
fires only when the state is close to one pipe and clearly closer to it than to the others.

**Related precedents.**
- *Ring attractors* in the brain (e.g., head-direction cells; Zhang, 1996; Kim et al., 2017) store information on stable ring-shaped manifolds.
- *Hopfield networks* (1982) store memories as point attractors reached by dissipation. This framework uses conservative rings instead.
- GLM-5.4 converted a trained GLM-5 into a looped model via continued training, so retrofitting structure into a trained model is feasible in practice.

## 6. Dynamic twisting of the pipes

Pipes may bend and twist, for example to follow context or to allow a change of mind. Three kinds of "torque":

| Type | Meaning | Driven by |
| :--- | :--- | :--- |
| Helical twist $\tau$ | The transverse frame rotates by a fixed angle per loop along the pipe (like a stellarator) | The scaffold itself (fixed) |
| Context deformation $\varepsilon$ | The whole pipe slowly bends or moves with context | Input and context |
| Feedback torque $\kappa$ | The particle's displacement pulls the pipe toward itself | The particle (dangerous) |

**Physics constraints.**
- *Noether's theorem:* energy is conserved only if the field is time-invariant. A time-varying pipe can pump energy in
  (parametric resonance, like pumping a swing).
- *Adiabatic theorem:* if the field changes much more slowly than the transverse oscillation, the action $J$ is approximately
  conserved and the particle follows the pipe automatically. Synchrotrons rely on this while ramping their magnets.
- *Kink instability:* if the particle bends its own pipe, the feedback can run away (in tokamaks this is bounded by the
  Kruskal–Shafranov limit).

**Three rules for safe twisting.**
1. **Who twists:** input, context, or slow global state. The particle should not drive its own pipe (or only weakly, $\kappa \ll 1$).
2. **How fast:** satisfy the adiabatic condition $\varepsilon \ll 1$ and avoid deformation rhythms near $\mu$ or $2\mu$.
3. **Topology:** pipes may bend and twist but never intersect or merge. Changing the answer goes through an explicit switch (Transfer phase).

Dependence of $\gamma_c$ on the input $x$ is unrestricted: $x$ is fixed during one loop run, so the field is still time-invariant.

**Update rule with torque** (transverse plane):

$$\delta^{(t+1)} = (1-\kappa)\,\mathbf{R}(\mu + \tau)\,\delta^{(t)}$$

$$\gamma_c^{(t+1)} = \gamma_c^{(t)} + \Delta\gamma_c(x, t) + \kappa\,\delta^{(t)}, \qquad \|\Delta\gamma_c\| \le 0.04\,a$$

With $\kappa = 0$ and $\Delta\gamma = 0$ this reduces to a purely conservative storage ring.

## 7. Parameter ranges

| Parameter | Meaning | Hard limit (theory) | Recommended | Default | Origin |
| :--- | :--- | :---: | :---: | :---: | :--- |
| $\mu_{\text{eff}} = \mu + \tau$ | Total transverse phase advance per loop | Not a low-order rational multiple of $2\pi$ | 130°–140° | **137.5°** | KAM: the golden-mean orbit is the most robust to perturbation |
| $\tau$ | Helical twist per loop | $\lvert\tau\rvert < \mu$ | $0.1\mu$–$0.5\mu$ | $0.3\mu$ | Twist is a correction; confinement comes from focusing (stellarator) |
| $\varepsilon$ | Pipe displacement per transverse period, as a fraction of $a$ | $\varepsilon \ll 1$ | ≤ 0.1 | 0.05 | Adiabatic theorem (≈ 4% of $a$ per loop at 137.5°) |
| $\Omega$ | Rhythm of periodic context deformation | Avoid $\Omega \approx \mu$, $2\mu$ | Outside ±15% of these | – | Parametric resonance |
| $\kappa$ | Feedback torque | $\kappa < 1$ | 0–0.2 | 0 | Safety factor $q = 1/\kappa \ge 5$, cf. tokamak practice $q \approx 3$–5 |
| $a$ | Pipe radius | $a < d_{\min}/2$ | $\le 0.35\,d_{\min}$ | $0.3\,d_{\min}$ | Keep at least a 30% gap between pipes |
| $A$ | Max oscillation amplitude | $A < a$ | $\le 0.7\,a$ | – | Dynamic-aperture margin (emittance < acceptance) |

Phases to avoid for $\mu_{\text{eff}}$: 120° (1/3), 144° (2/5), and more weakly 135° (3/8). The golden angle 137.5° lies
between them. Hard limits come from stability arguments; recommended values must be calibrated by experiment.

## 8. How the framework accounts for the existing results

| Observation | Explanation |
| :--- | :--- |
| Step decay wins on v2, loses on v3 | Time-based braking is free when depth is fixed (v2), harmful when depth varies (v3) |
| Radial containment works on v3 | State-based braking adapts to how far each input needs to travel |
| AC damping hurts on v3 | Local reversal cannot distinguish legitimate flips from pathological loops |
| Rotation ablation: stable orbit, rank 14.3, accuracy 28.6% | Circulation without a pipe, read out by position. The field did not collapse; the readout and confinement were missing |
| Strong sensitivity to the radius $R$ | A single radius stands in for a pipe geometry that should depend on the answer layout |
| Untreated loops lose rank | The block injects energy every step (a pump), driving drift; collapse comes from pumping, not from damping |

## 9. Falsifiable predictions

1. **Readout fix:** the same persistent rotation with a pipe-identity readout recovers accuracy from 28.6% while keeping high effective rank.
2. **Plateau-then-cliff under noise:** accuracy stays flat while the perturbation amplitude is below the pipe radius, then drops sharply (all methods in v2/v3 instead degrade gradually).
3. **No capture, no lock:** a purely conservative version without the capture step passes near pipes but fails to stay in them.
4. **Infinite depth:** with storage and pipe-identity readout, accuracy stays constant as loops increase without bound.
5. **Resonance:** $\mu_{\text{eff}}$ at low-order rationals (120°, 90°) degrades under perturbation; near 137.5° it does not.
6. **Adiabatic threshold:** context deformation below a critical $\varepsilon$ does not hurt accuracy; above it, accuracy drops sharply.
7. **Parametric resonance:** periodic deformation at $\Omega \approx 2\mu$ produces the strongest degradation.
8. **Kink:** particle-driven twist becomes unstable as $\kappa$ approaches 1, while the same twist amplitude driven by input stays stable.
9. **Retrofit:** installing the scaffold at inference on already-trained v2/v3 models, with pipe centres taken from their output layers, keeps deep-loop accuracy flat with little or no retraining.

## 10. Open problems

1. **Who lays the pipes for open-ended outputs.** One pipe per class works for classification; language models need compositional or networked pipes.
2. **Storage is not correctness.** The ring stores whatever the compute phase delivers; getting to the right pipe is still the Transformer's job.
3. **Capture criterion.** Capture too early locks in a wrong answer; too late wastes loops. The criterion needs its own theory.
4. **Middle layers.** States inside the loop are not guaranteed to live in the output geometry; the scaffold is best placed near the loop output.
5. **Late insight.** The Transfer phase allows changing answers, but when a switch should fire is undefined so far.

## 11. Torque as a cure for drift (pre-registered test results)

**Observation to fix.** Trained with 6 loops and tested with 64, the untreated loop drops from 100% to 66.9% accuracy,
and the hidden-state norm grows roughly linearly (about 57 at $T=6$, 760 at $T=64$). The block pushes in nearly the
same direction every step, so displacement grows like $t\,\|c\|$.

**Idea.** Rotate each step's push $u^{(t)}$ by a cumulative angle $k\theta$ before adding it to $h^{(t)}$. A constant push $c$
rotated by $\theta$ per step and summed stays bounded:

$$\Big\|\sum_{k=0}^{t-1} \mathbf{R}(k\theta)\, c\Big\| \;\le\; \frac{\|c\|}{\sin(\theta/2)} \quad \text{for all } t.$$

At the golden angle $\theta = 137.5^\circ$ the bound is about $1.07\,\|c\|$. Torque turns linear drift ("marathon") into
bounded circulation ("storage ring") without shrinking step norm ($\|v^{(t)}\| = \|u^{(t)}\|$).

**Experimental setup.** Pre-registered in [`PREREG_torque.md`](PREREG_torque.md) (commit `f556c34`) and run via
[`run_torque.py`](run_torque.py). Three untreated v2 baseline models (seeds `42, 123, 777`) were trained with $T\in[4,6]$;
torque was applied **only at inference** across angles $\{0^\circ, 90^\circ, 120^\circ, 137.5^\circ, 144^\circ\}$,
three subspace modes (`all_dims`, `null_only` via SVD of `head.weight`, and `null_rot_dec_zero`), and two onsets
(`from_t0` vs. `after_t6`).

### Results (3 seeds, $T=64$)

| Onset | Subspace | Angle $\theta$ | Clean Acc @ $T=64$ | Noisy Acc @ $T=64$ ($\sigma=1.5$) | Norm @ 64 | Eff. Rank @ 64 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| – | Baseline (untreated) | $0^\circ$ | 66.9% ± 1.0% | 44.4% ± 0.9% | 760.0 | 4.67 |
| `from_t0` | `all_dims` | $137.5^\circ$ | 4.7% ± 0.7% | 5.6% ± 0.3% | 28.6 | 11.72 |
| `from_t0` | `null_only` | $137.5^\circ$ | 61.2% ± 2.2% | 33.5% ± 1.7% | 653.1 | 5.05 |
| `after_t6` | `null_only` | $137.5^\circ$ | 72.4% ± 1.3% | 45.9% ± 1.6% | 655.3 | 4.38 |
| `after_t6` | `all_dims` | $90^\circ$ | **100.0% ± 0.0%** | 36.7% ± 0.4% | 65.6 | 6.57 |
| `after_t6` | `all_dims` | $120^\circ$ | **100.0% ± 0.0%** | 38.5% ± 0.5% | 66.4 | 6.56 |
| `after_t6` | `all_dims` | **$137.5^\circ$** | **100.0% ± 0.0%** | **39.7% ± 0.6%** | **67.5** | **6.51** |
| `after_t6` | `all_dims` | $144^\circ$ | **100.0% ± 0.0%** | 38.9% ± 0.8% | 66.2 | 6.56 |

![Torque test results](fig_torque.png)

### Pre-registered verdict & honest caveats

- **T1 (Torque cures drift without retraining): passed for `after_t6`, failed for `from_t0`.**
  When switched on after the compute phase (`after_t6`, `all_dims`), inference-only torque holds clean accuracy at
  **100.0% ± 0.0%** through $T=64$ (+33.1 pts over baseline) and locks hidden-state norm to a flat sawtooth around **67.5**
  (11.3× lower than baseline's 760.0) without shrinking step norm. However, applying torque from $t=0$ destroys computation
  (`all_dims`: 4.7%; `null_only`: 61.2%).
- **T2 (Excluding readout subspace beats rotating all dims): depends on phase.**
  During computation (`from_t0`), excluding the readout subspace is essential (61.2% vs. 4.7%). After computation (`after_t6`),
  the opposite holds: `all_dims` (100.0%, norm 67.5) decisively beats `null_only` (72.4%, norm 655.3), because the linear
  drift lives largely inside the 16D readout subspace itself.
- **T3 (Golden angle $137.5^\circ$ beats low-order rationals $90^\circ, 120^\circ$): confirmed under noise, ceiling on clean.**
  On clean graphs, all four angles achieve 100.0%. Under step noise ($\sigma=1.5$, `after_t6`, `all_dims`), $137.5^\circ$
  (39.7% ± 0.6%) beats $90^\circ$ (36.7% ± 0.4%, +3.0 pts $> 2\sigma$) and edges out $120^\circ$ (38.5% ± 0.5%, +1.2 pts $= 2\sigma$).
  *Caveat:* under continuous isotropic noise, all `all_dims` torque angles still fall below the untreated baseline (44.4%) by $T=64$,
  because rotating random noise does not cancel diffusive random walk ($\propto \sqrt{t}$), and smaller state norm makes a fixed
  random walk cause larger angular perturbation.
- **T4 (Practical caveat vs. early stopping / `step_decay`):**
  Because `after_t6` requires knowing when the compute phase ends ($t=6$), simply halting at $t=6$ would also achieve 100.0%
  clean accuracy on this fixed-depth task. Thus this experiment proves the **physical mechanism** (pure norm-preserving torque
  cancels linear drift in a trained Transformer without dissipation or retraining), not yet a practical advantage over stopping
  without a state-triggered capture criterion.

## 12. Automatic Capture trigger + Torque vs. Halt (v2 & v3 pre-registered results)

To remove the need to know $T_{\text{train}}$ in advance, we tested a parameter-free, time-agnostic, **per-token Capture
trigger** based on **low brittleness** (consecutive direction lock $\cos(u^{(t)}, u^{(t-1)}) > \tau_{\cos}$ for $K$ steps)
and optionally **high sharpness** (readout max probability $p_{\max} > \tau_p$). Pre-registered in
[`PREREG_capture.md`](PREREG_capture.md) (commit `05e00f4`) and run via [`run_capture_torque.py`](run_capture_torque.py)
on identical untreated baseline checkpoints (zero retraining; 3-point grid selected on validation seed 0, tested once on
seeds `42, 123, 777`).

Crucially, we included **`capture_both_halt`** (exact same Capture trigger, but setting $v^{(t)} = 0$ instead of applying
$137.5^\circ$ torque) to separate the effect of the Capture trigger from the effect of torque itself.

### Results (inference-only on untreated baselines, 3 test seeds)

| Method (inference-only) | v2 Clean @ 64 | v2 Norm @ 64 | v3 Score (mean ± std) | v3 $n=12$ @ 96 | v3 $n=24$ @ 96 | v3 $n=32$ @ 96 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (untreated) | 66.9% ± 1.0% | 760.0 | 0.232 ± 0.098 | 15.2% | 5.2% | 0.5% |
| Capture (drift only) + $137.5^\circ$ Torque | **95.6% ± 0.6%** | 70.3 | 0.308 ± 0.059 | 28.5% | 10.4% | 2.2% |
| Capture (drift + sharp) + $137.5^\circ$ Torque | 91.5% ± 0.2% | 78.0 | 0.283 ± 0.059 | 25.0% | 8.5% | 1.9% |
| **Capture (drift + sharp) + Halt ($v=0$)** | **100.0% ± 0.0%** | **25.2** | **0.538 ± 0.022** | **94.5%** | **51.4%** | **13.9%** |

![Automatic Capture + Torque vs Halt](fig_capture_torque.png)

### Pre-registered verdict (K1–K3)

- **K1 (v2 automatic cure without knowing $t=6$): passed.** Pure latent direction-lock Capture + $137.5^\circ$ torque
  lifts $T=64$ clean accuracy from 66.9% to **95.6% ± 0.6%** (+28.7 pts, norm $760 \to 70.3$) with zero knowledge of $T_{\text{train}}$.
- **K2 (v3 automatic cure for Torque): failed.** Both Torque variants improved v3 mean score (0.308 / 0.283 vs. 0.232),
  but did not clear the $2\sigma$ threshold ($0.196$).
- **K3 (Torque vs. Halt ablation): Halt wins decisively on both tasks.**
  Using the **exact same per-token Capture trigger**, simply halting ($v=0$) achieves **100.0% ± 0.0%** on v2 and
  **0.538 ± 0.022** on v3 (+0.306 over baseline, $>3\sigma$, taking $n=12$ @ 96 from 15.2% to **94.5%** and $n=24$ @ 96
  from 5.2% to **51.4%**) — all **zero-shot at inference time without retraining**.
- **Why Halt beats Torque here (hypothesis, not tested):** once a token is captured, rotating its update may inject
  rotating perturbations into neighboring tokens via attention, whereas halting leaves a settled representation for
  neighbors to read. No experiment here isolates this mechanism.
- **Limitation under heavy step noise ($\sigma=1.5$):** on noisy v2, random step noise kept $\cos(u^{(t)}, u^{(t-1)})$
  below threshold so Capture did not fire (`cap = 0.00`), falling back to baseline (44.4%).

### Caveats (added after review)

1. **Not a new idea.** Halting a token once its hidden state stops changing (state saturation, measured by cosine
   similarity between consecutive states) and its softmax is confident is essentially the exit rule of
   **CALM** (Schuster et al., *Confident Adaptive Language Modeling*, NeurIPS 2022), applied here across loop iterations
   instead of layers. Recurrent-depth models use similar convergence-based exits (e.g., Geiping et al., 2025).
   What this section shows is that such a rule works well on these looped toy tasks, not a new discovery.
2. **It supports route A, not route B.** Halting is dissipation (the state stops). Its win over torque is evidence
   *against* the conservative storage-ring idea (Sections 2–4) on these tasks, not for it.
3. **Halt was pre-registered as an ablation, not as the primary hypothesis.** The pre-registered primary claims were about
   torque (K1 passed on v2, K2 failed on v3). The Halt result is a strong secondary finding: it beat baseline on every
   seed (v3 per-seed: 0.515 / 0.569 / 0.531 vs. 0.159 / 0.371 / 0.167).
4. **Baseline checkpoints are not reproducible across runs.** The same seeds (42, 123, 777) retrained here gave v3
   baseline scores 0.159 / 0.371 / 0.167, versus 0.493 / 0.557 / 0.265 in Section-5 runs of `PAPER.md` (likely CPU
   thread-count nondeterminism amplified by this task's high variance). All methods in this section share the same
   checkpoints, so comparisons *within* the table are fair, but numbers must not be compared with `PAPER.md`
   (e.g., Lenz radial 0.587 was measured on different checkpoints).

**Main takeaway (revised):** a parameter-free, per-token convergence + confidence exit rule (CALM-style) applied
across loop iterations fixes overthinking on both toy tasks without retraining. Once it fires, halting beats torque,
which favors dissipation over conservation for these tasks.

## 13. From Inference-Only Halting to Training-Time Latent Fixed-Point Attractors (v2 & v3 pre-registered results)

### 13.1 Ceiling of inference-only halting on v3

Diagnostic scripts [`diag_v3_oracle_halt.py`](diag_v3_oracle_halt.py) and [`diag_v3_subspace_halt.py`](diag_v3_subspace_halt.py)
(results in [`results_v3_oracle_diag.json`](results_v3_oracle_diag.json) and [`results_v3_subspace_halt.json`](results_v3_subspace_halt.json))
measured how much headroom remains on frozen v3 baseline checkpoints (`seeds = 42, 123, 777`, $T=96$).

| Inference rule (frozen v3 baselines) | v3 Score | $n=12$ @ 96 | $n=24$ @ 96 | $n=32$ @ 96 | Norm $n=24$ @ 96 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` (untreated) | 0.445 ± 0.250 | 0.598 | 0.303 | 0.122 | 1376.7 |
| `baseline` `ever_seq_acc` / `peak_seq_acc` | – | 0.999 / 0.999 | 0.592 / 0.544 | 0.340 / 0.289 | – |
| `capture_both_halt` (local $\cos > 0.99, p_{\max} > 0.95, K=3$) | 0.587 ± 0.171 | 0.984 | 0.540 | 0.249 | 115.1 |
| `capture_no_early_halt` (forbid $t < i$ halt) | 0.587 ± 0.172 | 0.984 | 0.540 | 0.247 | – |
| `oracle_capture_correct` (converged + post-wavefront + right) | **0.590 ± 0.171** | 0.984 | 0.548 | 0.256 | – |
| `subspace_halt_2d` (freeze 2D $P(h)$ only) | 0.572 ± 0.186 | 0.947 | 0.518 | 0.256 | 430.7 |
| `subspace_halt_2d_renorm` (freeze $P(h)$ + hold $\|z_\perp\|$) | 0.581 ± 0.192 | 0.945 | 0.534 | 0.273 | 115.5 |
| `oracle_halt_wavefront` (freeze on first $t \ge i$ match) | 0.326 ± 0.123 | 0.749 | 0.210 | 0.053 | – |

**Two diagnostic takeaways:**
1. **Inference-only halting already saturates the frozen backbone.** `capture_both_halt` (`0.587`) sits within `0.003` of
   `oracle_capture_correct` (`0.590`), because untreated baselines only ever solve `59.2%` (`n=24`) and `34.0%` (`n=32`)
   of sequences at *any* step (`ever_seq_acc`). Even preventing premature pre-wavefront halts (`10.21%` of tokens at `n=32`,
   48.55% acc) yields `0.587`: those tokens simply converge confidently to the wrong parity after the wavefront.
2. **Naive or unnormalized halting interferes with downstream communication.** Freezing a binary token on its first $t \ge i$
   argmax match (`oracle_halt_wavefront`: `0.326`) locks unsettled states and corrupts `LocalBlock` inputs for tokens `i+1..N-1`.
   Freezing only the 2D readout subspace $P(h)$ while preserving orthogonal norm $\|z_\perp\|$ (`subspace_halt_2d_renorm`)
   slightly improves `n=32` (`0.273`, oracle `0.283`) over full-vector halt (`0.249`), whereas unrenormalized orthogonal growth
   (`norm = 430.7`) dilutes $P(h)$ inside `LayerNorm` (`0.572`). None beats `0.590` without retraining.

### 13.2 Training-time latent fixed-point attractors on v3

To raise the backbone OOD ceiling itself, we pre-registered ([`PREREG_jepa.md`](PREREG_jepa.md), [`run_jepa_v3.py`](run_jepa_v3.py),
[`results_jepa_v3.json`](results_jepa_v3.json)) and extended ([`PREREG_jepa_combo.md`](PREREG_jepa_combo.md), [`run_jepa_combo.py`](run_jepa_combo.py),
[`results_jepa_combo.json`](results_jepa_combo.json)) a training-time objective that unrolls $K=4$ extra unsupervised steps
beyond $T \in [12, 16]$ and pulls the normalized latent state back to a stop-gradient target $\operatorname{sg}(\operatorname{cn}(h_T))$:
$$\mathcal{L} = \operatorname{CE}(h_T, y) + \frac{\lambda}{K}\sum_{k=1}^{K} \big\|\operatorname{cn}(h_{T+k}) - \operatorname{sg}(\operatorname{cn}(h_T))\big\|_2^2.$$
Crucial ablations tested: (i) `ce_extra_k` (supervised CE over the same $T+4$ unroll), (ii) `jepa_pred` (a 2-layer MLP predictor
$g_\psi(\operatorname{cn}(h_{T+k}))$ discarded at inference), (iii) `jepa_fp_noisy` (Gaussian noise $\sigma_{\text{train}}=0.5$
injected on the $K$ extra steps), and (iv) `lenz_jepa_fp_noisy` (adding `lenz_radial` $R=160.0$). Validation tuning on
`seed=0` selected $\lambda=0.5$ for `jepa_fp` (`0.927` vs. `0.565` at $\lambda=2.0$) and `jepa_pred` (`0.457` vs. `0.000`).

| Method (v3, 3 test seeds) | Raw Score | `+ Halt` Score | Raw $n=24$/$32$@96 | `+ Halt` $n=24$/$32$@96 | `ever24` / `ever32` | Raw Norm24@96 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 0.445 ± 0.250 | 0.587 ± 0.171 | 0.303 / 0.122 | 0.540 / 0.249 | 0.592 / 0.340 | 1376.7 |
| `ce_extra_k` (same depth + labels) | 0.505 ± 0.118 | 0.551 ± 0.067 | 0.389 / 0.135 | 0.490 / 0.172 | 0.553 / 0.216 | 1056.7 |
| `lenz_radial` ($R=160$) | 0.413 ± 0.191 | 0.459 ± 0.155 | 0.332 / 0.104 | 0.389 / 0.100 | 0.516 / 0.208 | 290.5 |
| `jepa_pred` ($\lambda=0.5$) | 0.409 ± 0.193 | 0.566 ± 0.132 | 0.264 / 0.053 | 0.527 / 0.124 | 0.822 / 0.421 | 428.7 |
| `jepa_fp` ($\lambda=0.5$) | 0.718 ± 0.119 | 0.804 ± 0.128 | 0.494 / 0.295 | 0.827 / 0.544 | **0.992** / 0.822 | **213.8** |
| **`jepa_fp_noisy`** ($\lambda=0.5, \sigma_{\text{tr}}=0.5$) | **0.781 ± 0.150** | **0.811 ± 0.057** | 0.708 / 0.569 | **0.893 / 0.590** | 0.988 / **0.896** | 542.7 |
| `lenz_jepa_fp_noisy` ($R=160$) | 0.759 ± 0.204 | 0.697 ± 0.124 | **0.729 / 0.657** | 0.717 / 0.389 | 0.949 / 0.744 | 268.1 |

### 13.3 Cross-task test on v2 & complementarity with `lenz_radial`

We ran the matching pre-registered comparison on v2 (4-sink graph, `T_train in [4, 6]`, `T=64`) in [`PREREG_jepa_v2.md`](PREREG_jepa_v2.md)
([`run_jepa_v2.py`](run_jepa_v2.py), [`results_jepa_v2.json`](results_jepa_v2.json)) and [`PREREG_jepa_combo.md`](PREREG_jepa_combo.md)
([`run_jepa_combo.py`](run_jepa_combo.py), [`results_jepa_combo.json`](results_jepa_combo.json)). Validation (`seed=0`) selected
$\lambda=0.5$ for `jepa_fp` and `jepa_fp_noisy`, and $\lambda=2.0$ for `jepa_pred`.

| Method (v2 Raw, 3 test seeds) | `clean@64` | `noisy@64` ($\sigma=1.5$) | `ood@64` (depth $\ge 7$) | `norm@64` | `rank@64` | `+ Halt` `clean` / `noisy@64` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 0.663 ± 0.003 | 0.444 ± 0.009 | 0.996 ± 0.001 | 761.0 | 4.70 | **1.000** / 0.444 |
| `ce_extra_k` | 0.770 ± 0.015 | 0.489 ± 0.005 | **0.999 ± 0.001** | 792.5 | 4.04 | **1.000** / 0.489 |
| `lenz_radial` ($R=30$) | 0.949 ± 0.010 | 0.539 ± 0.012 | **0.999 ± 0.000** | **63.3** | 7.78 | **1.000** / 0.529 |
| `jepa_pred` ($\lambda=2.0$) | 0.950 ± 0.019 | 0.358 ± 0.020 | 0.937 ± 0.015 | 526.9 | 7.23 | 0.999 / 0.358 |
| `jepa_fp` ($\lambda=0.5$) | 0.417 ± 0.074 | 0.297 ± 0.008 | 0.582 ± 0.100 | 260.5 | 12.86 | **1.000** / 0.297 |
| `jepa_fp_noisy` ($\lambda=0.5, \sigma_{\text{tr}}=0.5$) | 0.995 ± 0.001 | 0.351 ± 0.008 | 0.985 ± 0.001 | 523.4 | 11.86 | **1.000** / 0.351 |
| `lenz_jepa_fp` ($R=30, \lambda=0.5$) | **1.000 ± 0.000** | 0.438 ± 0.027 | 0.983 ± 0.000 | 63.9 | 11.71 | **1.000** / 0.340 |
| **`lenz_jepa_fp_noisy`** ($R=30, \lambda=0.5, \sigma_{\text{tr}}=0.5$) | **0.999 ± 0.000** | **0.585 ± 0.037** | 0.988 ± 0.005 | 65.1 | 9.17 | **1.000** / 0.485 |

![Latent fixed-point attractors and Lenz complementarity](fig_jepa_dynamics.png)

### Pre-registered verdicts (`J1–J3`, `V1–V4`, `C1–C3`)

- **v3 (`J1–J3`):**
  - **J1 (Beat `baseline` & `lenz_radial` on raw Score): passed $>1\sigma$, $<2\sigma$.** `jepa_fp` (`0.718 ± 0.119`) beats `baseline`
    (`0.445 ± 0.250`, `+0.273`, `1.09σ`) and `lenz_radial` (`0.413 ± 0.191`, `+0.305`, `1.60σ`); `+ Halt` reaches `0.804 ± 0.128`.
  - **J2 (Raise OOD backbone ceiling): passed strongly.** `jepa_fp` lifts `ever24` from `0.592` to `0.992` and `ever32` from `0.340` to `0.822`.
  - **J3 (Latent consistency vs. supervised `ce_extra_k`): passed.** `ce_extra_k` actually drops `ever24/ever32` (`0.553 / 0.216`) and
    keeps `norm24@96 = 1056.7`, whereas `jepa_fp` cuts norm 6.4× (`213.8`) and beats `ce_extra_k` by `+0.213` raw (`+0.253` with `+ Halt`).
    `jepa_pred` (`raw = 0.409`) lets the training-only MLP absorb drift (`norm = 428.7`) instead of forcing block contraction.
- **v2 (`V1–V4`):**
  - **V1 (Noise-free `jepa_fp` cures v2 clean drift): failed.** Without noise, `jepa_fp` dropped to `0.417 ± 0.074` (`ood@64 = 0.582`)
    by satisfying the 4-step window via a brittle high-rank rotating orbit (`rank@64 = 12.86`). Adding latent noise (`jepa_fp_noisy`)
    broke that shortcut and hit `0.995 ± 0.001`.
  - **V2 (`jepa_fp` vs. `ce_extra_k` & `jepa_pred` on v2): reversed from v3.** On v2, noise-free `jepa_fp` (`0.417`) lost to both
    `ce_extra_k` (`0.770`) and `jepa_pred` (`0.950`); only `jepa_fp_noisy` (`0.995`) outperformed all of them.
  - **V3 (Noise robustness at $\sigma=1.5$): failed for JEPA alone.** Every standalone JEPA variant (`0.297–0.358`) lost to `baseline`
    (`0.444`) and `lenz_radial` (`0.539`), because local contraction around `norm ~ 523` has no global restoring force once $\sigma=1.5$
    noise kicks states off the training manifold.
  - **V4 (`ood@64 >= 0.99`): narrowly missed.** `jepa_fp_noisy` reached `0.985 ± 0.001` (`lenz_jepa_fp_noisy`: `0.988 ± 0.005`).
- **Combo (`C1–C3`):**
  - **C1 (v2 complementarity): passed on clean + noisy (`ood@64` 0.002 shy of 0.99).** `lenz_jepa_fp_noisy` achieved **both**
    `clean@64 = 0.999 ± 0.000` and `noisy@64 = 0.585 ± 0.037`, beating every single component (`lenz_radial`: `0.949 / 0.539`;
    `jepa_fp_noisy`: `0.995 / 0.351`; `lenz_jepa_fp`: `1.000 / 0.438`).
  - **C2 (Unified `jepa_fp_noisy` on v3): passed on all metrics.** `jepa_fp_noisy` improved over `jepa_fp` on raw Score (`0.781` vs.
    `0.718`), `+ Halt` Score (**`0.811 ± 0.057`** vs. `0.804 ± 0.128`, halving seed std; `n24@96 = 89.3%`, `n32@96 = 59.0%`), and
    `ever32` (`0.896` vs. `0.822`).
  - **C3 (v3 complementarity): `lenz_radial` slightly hurts v3.** `lenz_jepa_fp_noisy` (`raw 0.759`, `+ Halt 0.697`, `ever32 0.744`)
    underperformed `jepa_fp_noisy`, as a fixed radial wall (`R=160`) impeded one seed (`seed=123`: `ever32 = 0.285`).

### Physical synthesis & honest caveats

1. **Clear division of labor:**
   - `jepa_fp_noisy` builds a **task-general contractive latent attractor** (clean `0.995` on v2; `0.781` raw / `0.811` `+ Halt` on v3)
     without a hand-tuned radius.
   - `lenz_radial` supplies a **global analytic restoring potential** when heavy external step noise ($\sigma=1.5$) kicks states out
     of local learned basins (`lenz_jepa_fp_noisy`: `0.999` clean + `0.585` noisy on v2), but can hinder noiseless long-range propagation (`v3`).
   - `Capture + Halt` provides an inference-only exit rule once the backbone actually computes the answer (`0.781 -> 0.811` on v3),
     but remains blind under heavy step noise (`cap_noisy@64 = 0.000` across all methods).
2. **Conceptual connection, not a novel algorithm:** penalizing extra-step latent drift toward a stop-gradient state is closely related
   to fixed-point / Jacobian regularization in Deep Equilibrium Models (Bai et al., 2019), denoising contractive attractors, and
   self-prediction targets in JEPA (LeCun, 2022). What these experiments isolate is *why* normalizing the entire latent state under
   perturbation outperforms both output-only extra supervision (`ce_extra_k`) and predictor-mediated MSE (`jepa_pred`) on looped extrapolation.
3. **Statistical & experimental limits:** with 3 test seeds, raw v3 gains clear $1\sigma$ (`+1.09\sigma` to `+1.60\sigma`) rather than
   $2\sigma$ (`jepa_fp_noisy` `+ Halt` clears `0.811` vs. `0.587` by `1.31\sigma` using the larger std, or `3.9\sigma` of its own std).
   No v3 checkpoints or training runs are claimed reproducible across distinct CPU thread environments (all comparisons above share
   identical splits and runtime settings).

## References

- Bai, S., Kolter, J. Z., & Koltun, V. (2019). Deep equilibrium models. *NeurIPS*.
- Courant, E. D., & Snyder, H. S. (1958). Theory of the alternating-gradient synchrotron. *Annals of Physics*, 3(1).
- Hoffer, E., Hubara, I., & Soudry, D. (2018). Fix your classifier: the marginal value of training the last weight layer. *ICLR*.
- Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. *PNAS*, 79(8).
- Kim, S. S., Rouault, H., Druckmann, S., & Jayaraman, V. (2017). Ring attractor dynamics in the *Drosophila* central brain. *Science*, 356(6340).
- LeCun, Y. (2022). A path towards autonomous machine intelligence. *OpenReview preprint*.
- Papyan, V., Han, X. Y., & Donoho, D. L. (2020). Prevalence of neural collapse during the terminal phase of deep learning training. *PNAS*, 117(40).
- Schuster, T., Fisch, A., Gupta, J., Dehghani, M., Bahri, D., Tran, V. Q., Tay, Y., & Metzler, D. (2022). Confident adaptive language modeling. *NeurIPS*.
- Spitzer, L. (1958). The stellarator concept. *Physics of Fluids*, 1(4).
- Wu, R., & Papyan, V. (2024). Linguistic collapse: neural collapse in (large) language models. *NeurIPS*.
- Zhang, K. (1996). Representation of spatial orientation by the intrinsic dynamics of the head-direction cell ensemble. *Journal of Neuroscience*, 16(6).
- Standard results used: Liouville's theorem, Noether's theorem, the adiabatic theorem, KAM theory, the Kruskal–Shafranov stability limit.
