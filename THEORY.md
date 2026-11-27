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

## 11. Torque as a cure for drift (hypothesis, planned test)

**Observation to fix.** Trained with 6 loops and tested with 64, the untreated loop drops from 100% to about 67% accuracy,
and the hidden-state norm grows roughly linearly (about 60 at $T=6$, about 760 at $T=64$). The block pushes in nearly the
same direction every step, so displacement grows like $t\,\|c\|$.

**Idea.** Rotate each step's push by an angle $\theta$ before adding it. A constant push $c$ rotated by $\theta$ per step and
summed stays bounded:

$$\Big\|\sum_{k=0}^{t-1} \mathbf{R}(\theta)^k c\Big\| \;\le\; \frac{\|c\|}{\sin(\theta/2)} \quad \text{for all } t.$$

At the golden angle $\theta = 137.5^\circ$ the bound is about $1.07\,\|c\|$: after 64 loops the total displacement is about
one step's worth. Torque turns linear drift ("marathon") into bounded circulation ("storage ring").

**Condition.** The rotation must not move the state across decision boundaries (the failure mode of the 28.6% rotation
ablation). So torque is applied only in directions that do not affect the readout, i.e. outside the decision subspace.
Inside the decision subspace, updates are left unchanged (or lightly braked).

**Predictions.**

| Prediction | Expected observation if true |
| :--- | :--- |
| Torque cures drift | Norm stops growing at $T=64$; accuracy stays close to its $T=6$ level |
| Readout directions must be excluded | Rotating all dimensions loses accuracy; rotating only non-readout dimensions does not |
| Golden angle is most stable | $\theta = 137.5^\circ$ beats rational angles such as 90° and 120° |
| No training needed | Applying torque only at inference already helps |

**Planned test** (v2 graph task, about 20–30 minutes on CPU, criteria to be fixed before running):
1. Train an untreated looped model; apply torque **only at inference**; check whether $T=64$ accuracy recovers from about 67%.
2. Sweep $\theta \in \{0^\circ, 90^\circ, 120^\circ, 137.5^\circ, 144^\circ\}$ to test the golden-angle prediction.
3. Compare rotating all dimensions vs. only dimensions outside the decision subspace.
4. 3 seeds, compared against the strongest v2 baseline (step decay, 98.5%).

## References

- Courant, E. D., & Snyder, H. S. (1958). Theory of the alternating-gradient synchrotron. *Annals of Physics*, 3(1).
- Hoffer, E., Hubara, I., & Soudry, D. (2018). Fix your classifier: the marginal value of training the last weight layer. *ICLR*.
- Hopfield, J. J. (1982). Neural networks and physical systems with emergent collective computational abilities. *PNAS*, 79(8).
- Kim, S. S., Rouault, H., Druckmann, S., & Jayaraman, V. (2017). Ring attractor dynamics in the *Drosophila* central brain. *Science*, 356(6340).
- Papyan, V., Han, X. Y., & Donoho, D. L. (2020). Prevalence of neural collapse during the terminal phase of deep learning training. *PNAS*, 117(40).
- Spitzer, L. (1958). The stellarator concept. *Physics of Fluids*, 1(4).
- Wu, R., & Papyan, V. (2024). Linguistic collapse: neural collapse in (large) language models. *NeurIPS*.
- Zhang, K. (1996). Representation of spatial orientation by the intrinsic dynamics of the head-direction cell ensemble. *Journal of Neuroscience*, 16(6).
- Standard results used: Liouville's theorem, Noether's theorem, the adiabatic theorem, KAM theory, the Kruskal–Shafranov stability limit.
