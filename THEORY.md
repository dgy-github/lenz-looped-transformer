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

## References

- Courant, E. D., & Snyder, H. S. (1958). Theory of the alternating-gradient synchrotron. *Annals of Physics*, 3(1).
- Hoffer, E., Hubara, I., & Soudry, D. (2018). Fix your classifier: the marginal value of training the last weight layer. *ICLR*.
- Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. *PNAS*, 79(8).
- Kim, S. S., Rouault, H., Druckmann, S., & Jayaraman, V. (2017). Ring attractor dynamics in the *Drosophila* central brain. *Science*, 356(6340).
- Papyan, V., Han, X. Y., & Donoho, D. L. (2020). Prevalence of neural collapse during the terminal phase of deep learning training. *PNAS*, 117(40).
- Schuster, T., Fisch, A., Gupta, J., Dehghani, M., Bahri, D., Tran, V. Q., Tay, Y., & Metzler, D. (2022). Confident adaptive language modeling. *NeurIPS*.
- Spitzer, L. (1958). The stellarator concept. *Physics of Fluids*, 1(4).
- Wu, R., & Papyan, V. (2024). Linguistic collapse: neural collapse in (large) language models. *NeurIPS*.
- Zhang, K. (1996). Representation of spatial orientation by the intrinsic dynamics of the head-direction cell ensemble. *Journal of Neuroscience*, 16(6).
- Standard results used: Liouville's theorem, Noether's theorem, the adiabatic theorem, KAM theory, the Kruskal–Shafranov stability limit.
