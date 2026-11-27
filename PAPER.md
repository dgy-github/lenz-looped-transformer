# Lenz-Looped Transformers: Preventing Latent Drift, Limit Cycles, and Meta-Observer Collapse via Passive Inductive Fields

> **TL;DR:** Scaling test-time compute via recurrent-depth architectures (such as GLM-5.4's Loop Transformer) exposes a fundamental dynamical trade-off: **unconstrained deep loops** suffer from unbounded latent drift and rank collapse ("marathon overthinking"), whereas **learned active meta-controllers** (halting/gating networks) suffer from out-of-distribution **observer collapse**. Inspired by **Lenz's Law** in electromagnetism, we introduce a strictly **passive** inductive field in latent space—combining *radial back-EMF containment*, *AC eddy-current damping*, and *skew-symmetric magnetic steering*. On a 4-sink fixed-point graph reasoning benchmark extrapolated to $10.7\times$ training loop depth ($T=6 \to 64$), **Lenz-Looped Transformers** maintain **98.4%** accuracy at $T=32$ (**+17.8 pts** over baseline) and **90.6%** at $T=64$ (**+24.0 pts** over baseline, **+20.6 pts** over Active Meta-Gate), while reducing latent norm explosion by **$8.8\times$**, suppressing runaway drift velocity by **$39.3\times$**, and preventing effective-rank collapse—with **zero extra learned observer parameters**.

---

## 1. Introduction

Recent frontier models such as **GLM-5.4** have demonstrated that **Looped Transformers**—architectures that iteratively reuse a weight-shared block of layers multiple times per token—can achieve the effective reasoning depth of multi-trillion-parameter networks at a fraction of the static parameter footprint.

Currently, commercial deployments stabilize this architecture by fixing a shallow recurrence count (e.g., 2 passes through a 28-layer core block). However, as the field moves toward **deep or adaptive recurrent depth** ($T \gg 2$ latent reasoning iterations), a core dynamical instability emerges:

1. **Marathon Drift & Overthinking:** When a Looped Transformer is unrolled well beyond its training depth ($T_{\text{test}} \gg T_{\text{train}}$), residual updates accumulate along a dominant ray ($h^{(t)} \approx h^{(0)} + t \cdot c$), causing the latent norm $\|h^{(t)}\|_2$ to grow linearly without bound. This eventually drowns out the input-anchored representation $x$, degrading prediction accuracy.
2. **Representation (Rank) Collapse:** Repeated application of the same nonlinear operator compresses token representations into a low-dimensional subspace, driving down effective rank.
3. **Meta-Observer Collapse (The "Active Judge" Trap):** A natural instinct is to introduce a higher-level learned controller—an *active meta-observer* (e.g., a learned halting head or per-dimension meta-gate)—to monitor the loop and issue stop/steer signals. Yet because this observer is itself trained only up to $T_{\text{train}}$, it suffers from **distribution shift at deep loops**: it either hallucinates premature stops or fails to damp runaway states entirely (which we verify empirically in Section 5).

### Core Idea: Replace the Active Judge with a Passive Magnetic Field

In physics, **Lenz's Law** solves an analogous stability problem without any central controller: *an induced electromagnetic field always opposes the **rate of change** of magnetic flux that produces it, never the steady state itself.*

Translated into latent-space dynamics:
* **Steady reasoning ("DC current")** experiences near-zero inductive resistance and proceeds unimpeded.
* **Unbounded radial drift or high-frequency oscillation ("flux expansion / AC limit cycles")** automatically induces an opposing **back-EMF** and **eddy-current damping**.
* **Passivity prevents observer collapse:** Because the inductive field has no active learned policy and injects zero energy when the latent trajectory is well-behaved, it cannot hallucinate wrong control signals out-of-distribution.

---

## 2. Preliminaries: Latent Dynamics of Looped Transformers

Consider a Looped Transformer with a prelude encoder $x = \text{Prelude}(\text{input}) \in \mathbb{R}^{N \times d}$, a weight-shared Transformer block $f_\theta$, and a readout coda. A standard looped update runs for $t = 0, \dots, T-1$:

$$h^{(0)} = x, \qquad u^{(t)} = f_\theta(h^{(t)}, x), \qquad h^{(t+1)} = h^{(t)} + u^{(t)}$$

In contrast, an **Active Meta-Gate** baseline introduces a learned observer network $g_\psi$:

$$g^{(t)} = \sigma\!\left(W_g [h^{(t)} \,\|\, u^{(t)}]\right), \qquad h^{(t+1)} = h^{(t)} + g^{(t)} \odot u^{(t)}$$

As we show in Section 5, both formulations exhibit linear norm explosion ($\|h^{(t)}\|_2 \propto t$), constant non-zero drift velocity ($\|h^{(t)} - h^{(t-1)}\|_2 \approx \text{const}$), and severe rank collapse when unrolled to $T = 64$.

---

## 3. Method: The Lenz Inductive Field

We define the **latent magnetic flux vector** at iteration $t$ as the radial excursion of the hidden state away from the input-anchored manifold:

$$r^{(t)} = h^{(t)} - x, \qquad \hat{r}^{(t)} = \frac{r^{(t)}}{\|r^{(t)}\|_2 + \epsilon}, \qquad \phi^{(t)} = \frac{\|r^{(t)}\|_2}{R_0}$$

where $R_0 > 0$ is the characteristic containment radius (matching the natural equilibrium scale of the prelude/core).

### 3.1 Radial Magnetic Containment (Passive Back-EMF)

We orthogonally decompose the raw block update $u^{(t)}$ into a **radial (flux-expanding)** component and a **tangential (manifold-preserving)** component:

$$u_{\text{rad}}^{(t)} = \langle u^{(t)}, \hat{r}^{(t)} \rangle\, \hat{r}^{(t)}, \qquad u_{\text{tan}}^{(t)} = u^{(t)} - u_{\text{rad}}^{(t)}$$

When $\langle u^{(t)}, \hat{r}^{(t)} \rangle > 0$ (outward radial flux expansion), Lenz's back-EMF creates a smooth Meissner-like containment barrier past the equilibrium shell $\phi_0 = 0.85$:

$$\xi^{(t)} = \mathrm{ReLU}\!\left(\phi^{(t)} - \phi_0\right), \qquad \alpha_{\text{rad}}(\xi) = \exp\!\left(-\kappa_{\text{emf}}\, \xi^2\right), \qquad \alpha_{\text{tan}}(\xi) = \exp\!\left(-\kappa_{\text{tan}}\, \xi^2\right)$$

$$u_{\text{cont}}^{(t)} = \begin{cases} \alpha_{\text{rad}}(\xi^{(t)})\, u_{\text{rad}}^{(t)} + \alpha_{\text{tan}}(\xi^{(t)})\, u_{\text{tan}}^{(t)}, & \text{if } \langle u^{(t)}, \hat{r}^{(t)} \rangle > 0 \\ u_{\text{rad}}^{(t)} + \alpha_{\text{tan}}(\xi^{(t)})\, u_{\text{tan}}^{(t)}, & \text{otherwise.} \end{cases}$$

**Key geometric properties:**
1. **Strictly zero interference inside the bottle ($\phi \le \phi_0$):** During early reasoning steps, $\xi^{(t)} = 0 \implies \alpha_{\text{rad}} = \alpha_{\text{tan}} = 1$, preserving 100% of the backbone's expressivity.
2. **Asymmetric radial containment:** Inward restorative moves ($\langle u, \hat{r} \rangle \le 0$) are never damped, while outward runaway drift is smoothly braked—forming a soft "magnetic bottle" (analogous to Tokamak confinement).
3. **Tangential reasoning preserved longer ($\kappa_{\text{tan}} < \kappa_{\text{emf}}$):** Even near the containment boundary, tangential updates along the semantic manifold can still refine answers before smoothly settling to a fixed point.

### 3.2 AC Eddy-Current Damping & Skew-Symmetric Magnetic Steering

To guard against high-frequency limit cycles (ping-pong oscillation between conflicting hypotheses), we track the previous step velocity $v^{(t-1)} = h^{(t)} - h^{(t-1)}$ and measure **cross-step flux reversal**:

$$\rho^{(t)} = \mathrm{ReLU}\!\left(-\frac{\langle u_{\text{cont}}^{(t)}, v^{(t-1)} \rangle}{\|u_{\text{cont}}^{(t)}\|_2 \|v^{(t-1)}\|_2 + \epsilon}\right) \in [0, 1]$$

* For smooth forward reasoning ("DC current"), $\langle u_{\text{cont}}^{(t)}, v^{(t-1)} \rangle \ge 0 \implies \rho^{(t)} = 0$, so **this term is strictly inactive**.
* When reversing ($\rho^{(t)} > 0$), we apply passive eddy-current damping to the acceleration $a^{(t)} = u_{\text{cont}}^{(t)} - v^{(t-1)}$:

$$u_{\text{damp}}^{(t)} = u_{\text{cont}}^{(t)} - \gamma \rho^{(t)} \frac{\|a^{(t)}\|_2}{\|a^{(t)}\|_2 + \tau}\, a^{(t)}$$

followed by an **exact $O(d)$ skew-symmetric magnetic rotation** $\exp(\theta^{(t)} \mathbf{B}^{(t)})$ with angle $\theta^{(t)} = \beta \rho^{(t)}$ and rank-2 skew-symmetric generator $\mathbf{B}^{(t)} = \hat{u}_\perp \hat{v}^\top - \hat{v} \hat{u}_\perp^\top$ (where $\mathbf{B}^\top = -\mathbf{B}$). Because $\exp(\theta \mathbf{B})$ is strictly orthogonal, it preserves vector norm while deflecting oscillatory momentum out of the 1D ping-pong plane.

### 3.3 Passivity Property (Why It Avoids Meta-Observer Collapse)

Because every scaling factor satisfies $\alpha \in (0, 1]$, the eddy term strictly opposes reversing acceleration, and $\exp(\theta \mathbf{B})$ is norm-preserving:

$$\|v^{(t)}\|_2 \le \|u^{(t)}\|_2 \quad \text{and} \quad \lim_{\phi^{(t)} \to \infty} \|v^{(t)}\|_2 = 0$$

The controller is **strictly passive**: it cannot amplify out-of-distribution perturbations or hallucinate exogenous drift, eliminating the failure mode of active learned observers.

---

## 4. Drop-In PyTorch Implementation

The entire Lenz Inductive Field requires **zero additional learned parameters** and runs in $O(d)$ time per token:

```python
class LenzInductiveField(nn.Module):
    def __init__(self, r_scale=42.0, back_emf=3.5, mag_steer=0.25, eddy_gamma=0.55, tau=1.0):
        super().__init__()
        self.r_scale, self.back_emf = r_scale, back_emf
        self.mag_steer, self.eddy_gamma, self.tau = mag_steer, eddy_gamma, tau

    def forward(self, u, h, x_anchor, v_prev):
        eps = 1e-6
        # 1. Radial Magnetic Containment (Passive Back-EMF / Meissner Barrier)
        r = h - x_anchor
        r_norm = r.norm(dim=-1, keepdim=True)
        r_hat = r / (r_norm + eps)
        u_rad_s = (u * r_hat).sum(dim=-1, keepdim=True)
        u_rad = u_rad_s * r_hat
        u_tan = u - u_rad

        excess = F.relu(r_norm / self.r_scale - 0.85)
        rad_damp = torch.exp(-self.back_emf * (excess ** 2))
        tan_damp = torch.exp(-1.8 * (excess ** 2))
        u_c = torch.where(u_rad_s > 0, u_rad * rad_damp, u_rad) + u_tan * tan_damp

        if v_prev is None:
            return u_c

        # 2. AC Eddy Damping + Norm-Preserving Skew-Symmetric Deflection
        cos_sim = (u_c * v_prev).sum(dim=-1, keepdim=True) / (
            u_c.norm(dim=-1, keepdim=True) * v_prev.norm(dim=-1, keepdim=True) + eps
        )
        rho = F.relu(-cos_sim)
        a = u_c - v_prev
        a_norm = a.norm(dim=-1, keepdim=True)
        u_d = u_c - (self.eddy_gamma * rho * (a_norm / (a_norm + self.tau))) * a

        v_hat = v_prev / (v_prev.norm(dim=-1, keepdim=True) + eps)
        proj = (u_d * v_hat).sum(dim=-1, keepdim=True)
        u_perp = u_d - proj * v_hat
        u_perp_norm = u_perp.norm(dim=-1, keepdim=True)
        u_perp_hat = u_perp / (u_perp_norm + eps)
        theta = self.mag_steer * rho
        return (
            (proj * torch.cos(theta) - u_perp_norm * torch.sin(theta)) * v_hat
            + (proj * torch.sin(theta) + u_perp_norm * torch.cos(theta)) * u_perp_hat
        )
```

---

## 5. Experiments

### 5.1 Benchmark: Fixed-Point Functional Graph Sink Reachability

We evaluate on a clean, controlled iterative reasoning benchmark: **4-Sink Functional Graph Sink Reachability** ($N=16$ nodes, 4 absorbing sinks per graph, where each node $i$ has a pointer $\text{next}[i]$ forming directed chains into one of 4 sinks). The model must predict the absorbing fixed-point sink $f^{(\infty)}(i)$ for every node simultaneously.

* **Backbone:** Identical 1-block Looped Transformer ($d_{\text{model}}=64$, 4 heads, $d_{\text{ff}}=128$) trained for 600 steps (AdamW, cosine LR) across **3 random seeds** (`42, 123, 777`).
* **Training Regime:** Chains of depth $1\text{–}5$, trained with randomized loop depth $T_{\text{train}} \in \{4, 5, 6\}$.
* **Evaluation Regimes (unrolled up to $T = 64$, i.e. $10.7\times$ training depth):**
  1. **Overthinking Stability (Clean):** 512 held-out 4-sink graphs. Does accuracy hold when looping $10\times$ longer than needed?
  2. **Perturbed-Loop Stability (Passivity Stress Test):** Injecting Gaussian perturbation $\epsilon \sim \mathcal{N}(0, 1.5^2 I)$ into each loop update $u^{(t)}$ to test Lyapunov/passivity robustness over 64 iterations.
  3. **Latent Space Diagnostics:** Mean L2 norm $\|h^{(t)}\|_2$, step velocity $\|v^{(t)}\|_2$, and token-level **Effective Rank** $\exp\!\left(-\sum_i p_i \log p_i\right)$ of singular values.

### 5.2 Quantitative Results

| Model | $T=6$ Acc | $T=16$ Acc | $T=32$ Acc | $T=64$ Acc | $T=64$ Perturbed Acc | $T=64$ Norm $\downarrow$ | $T=64$ Velocity $\downarrow$ | $T=64$ Eff. Rank $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard Looped (Baseline)** | $1.000 \pm .000$ | $0.983 \pm .002$ | $0.806 \pm .005$ | $0.666 \pm .007$ | $0.444 \pm .009$ | $759.8 \pm 6.9$ | $13.37 \pm 0.17$ | $4.67 \pm 0.16$ |
| **Active Meta-Gate (Observer)** | $1.000 \pm .000$ | $0.980 \pm .003$ | $0.837 \pm .010$ | $0.700 \pm .004$ | $0.529 \pm .011$ | $790.0 \pm 18.1$ | $14.03 \pm 0.42$ | $4.36 \pm 0.15$ |
| **Lenz-Looped (Ours)** | **$1.000 \pm .000$** | **$1.000 \pm .000$** | **$0.984 \pm .004$** | **$0.906 \pm .008$** | **$0.543 \pm .018$** | **$86.1 \pm 0.1$** | **$0.34 \pm 0.01$** | **$7.25 \pm 0.27$** |

*Table 1: Mean $\pm$ std across 3 random seeds (512 test graphs each). All models reach 100% accuracy at $T_{\text{train}}=6$, but diverge dramatically when extrapolated to deep loops ($T=16\text{–}64$).*

![Overthinking Stability and Perturbed-Loop Stability](fig1_stability_and_extrapolation.png)
*Figure 1: (a) On clean 4-sink graphs, Standard Looped collapses to 66.6% and Active Meta-Gate collapses to 70.0% by $T=64$, whereas Lenz-Looped stays at **100.0%** through $T=16$, **98.4%** at $T=32$ (+17.8 pts), and **90.6%** at $T=64$ (+24.0 pts). (b) Under continuous step-wise noise ($\sigma=1.5$), Lenz-Looped sustains the highest deep-loop accuracy at $T=64$ (54.3% vs. 44.4% baseline) without any learned noise-filtering gate.*

![Latent Space Dynamics](fig2_latent_dynamics.png)
*Figure 2: Latent space diagnostics across $t=1\dots 64$. (a) Baseline and Active Meta-Gate exhibit linear norm explosion ($\sim 760\text{–}790$), whereas Lenz-Looped saturates into a rock-solid containment plateau ($86.1 \pm 0.1$). (b) Step velocity stays pinned at $13.4\text{–}14.0$/step forever in both baselines (runaway marathon drift), while Lenz-Looped peaks during active reasoning and decays passively by **$39.3\times$** to $0.34$. (c) Effective rank collapses to $4.36\text{–}4.67$ in baselines (Active Meta-Gate collapses worst), while Lenz-Looped preserves $7.25$ effective rank (higher than its own $T=6$ rank of $7.10$).*

### 5.3 Key Empirical Findings

1. **Active Meta-Gates Suffer from Observer Collapse:** Adding a learned per-dimension observer gate (`Active Meta-Gate`) yields higher norm variance ($\pm 18.1$), **higher runaway velocity** ($14.03$ vs. $13.37$), and **worse rank collapse** ($4.36$ vs. $4.67$) than the vanilla baseline at $T=64$. Because the gate was never trained at $T \gg 6$, it fails to halt runaway drift out-of-distribution.
2. **Primary Failure Mode is Radial DC Drift, Not Just AC Oscillation:** In early ablations, a purely AC-reversal detector ($\rho > 0$ only) remained nearly inactive because deep-loop failure in pre-norm Transformers manifests primarily as **unbounded radial DC drift** ($\cos(v^{(t)}, v^{(t-1)}) \approx +1$). Incorporating **radial back-EMF containment** directly resolves this.
3. **Warning Against Perpetual Magnetic Spin:** In another ablation where suppressed radial energy was continuously converted into tangential rotation even when $\rho = 0$, the hidden state remained bounded ($\|h\| \approx 40$) and high-rank ($\approx 14.3$), **but orbited the containment sphere indefinitely**, rotating predictions off the classification hyperplane (confirming the physical intuition that a static uniform magnetic field induces circular limit cycles!). Restricting skew-symmetric deflection strictly to $\rho > 0$ eliminated this failure mode.

---

## 6. Limitations & Future Work

* **Scale & Language Modeling:** Our verification uses a synthetic fixed-point graph benchmark ($N=16$, $d=64$). Validating Lenz-Looped containment on large-scale language/code pretraining (e.g., GLM-5.4-style continued-training loop adaptation) is the natural next step.
* **Characteristic Radius $R_0$:** Here $R_0$ was set from the natural equilibrium norm of the prelude/core; in large-scale LLMs, setting $R_0$ dynamically relative to the prelude norm (e.g., $R_0 = c \cdot \|x\|_2$) or per-layer RMS makes the field scale-invariant.
* **Over-Damping vs. Multi-Stage "Aha!" Shifts:** For tasks requiring abrupt latent phase transitions after many quiet steps, pairing passive Lenz damping with a lightweight external verifier (e.g., code execution or formal check) could allow controlled energy re-injection without sacrificing passivity.

---

## Reproducibility

All experiments and figures can be reproduced in ~5 minutes on CPU:
```bash
python run_experiment.py
python plot_results.py
```
