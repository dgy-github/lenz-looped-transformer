# Lenz-Looped Transformers: Preventing Latent Drift, Limit Cycles, and Meta-Observer Collapse via Passive Inductive Fields

**Author:** dgy-github  
**Date:** November 2026  
**Code & Reproducibility:** [github.com/dgy-github/lenz-looped-transformer](https://github.com/dgy-github/lenz-looped-transformer)

---

## Abstract

Scaling test-time compute through recurrent-depth architectures—exemplified by recent frontier **Looped Transformers** such as **GLM-5.4**—enables deep multi-step latent reasoning without proportionally inflating static parameter counts. However, unrolling weight-shared Transformer blocks well beyond their training recurrence depth ($T_{\text{test}} \gg T_{\text{train}}$) exposes a fundamental dynamical instability. Standard residual loops accumulate unchecked radial drift ($\|h^{(t)}\|_2 \propto t$) and undergo severe representation rank collapse ("marathon overthinking"). A natural remedy—introducing a higher-level learned meta-controller (e.g., an active halting head or per-dimension meta-gate) to monitor and brake the loop—suffers from **Meta-Observer Collapse**: because the controller itself is never trained at extreme loop depths, out-of-distribution hidden states cause its gating policy to miscalibrate, yielding even worse rank collapse and higher variance than the uncontrolled baseline.

Drawing from **Lenz's Law** in classical electromagnetism and **passivity theory** in nonlinear control, we replace the active learned observer with a strictly **passive inductive field** operating directly in latent space. Our **Lenz Inductive Field** introduces zero additional learned parameters, runs in $O(d)$ time per token, and couples three complementary physical mechanisms: (i) a **Meissner-like radial back-EMF containment barrier** that exerts zero interference inside the equilibrium reasoning shell while exponentially braking unbounded radial flux expansion outside it; (ii) **AC eddy-current damping** that remains strictly dormant during steady forward reasoning ("DC current") and activates only upon cross-step velocity reversals ("AC limit cycles"); and (iii) **norm-preserving skew-symmetric magnetic steering** via exact $O(d)$ Givens rotations in $\mathrm{SO}(d)$ to deflect oscillatory momentum into orthogonal directions without collapsing representation rank.

We establish formal boundedness, zero-interference expressivity, and strict passivity guarantees for the proposed dynamics. Empirically, on a controlled 4-sink fixed-point functional graph reasoning benchmark extrapolated to $10.7\times$ training loop depth ($T_{\text{train}}=6 \to T_{\text{test}}=64$ across 3 random seeds), **Lenz-Looped Transformers** maintain **100.0%** accuracy through $T=16$, **98.4%** at $T=32$ (**+17.8 pts** over Standard Looped; **+14.7 pts** over Active Meta-Gate), and **90.6%** at $T=64$ (**+24.0 pts** over Standard Looped; **+20.6 pts** over Active Meta-Gate). Simultaneously, Lenz containment reduces latent norm explosion by **$8.8\times$** ($759.8 \to 86.1 \pm 0.1$), suppresses runaway drift velocity by **$39.3\times$** ($13.37 \to 0.34$), prevents effective-rank collapse ($7.25$ vs. $4.36\text{–}4.67$), and asymptotically overtakes learned meta-gates under continuous step-wise latent perturbations ($\sigma=1.5$).

---

## 1. Introduction

For the past several years, scaling laws in large language models (LLMs) have been dominated by two axes: increasing physical parameter count during pretraining and increasing explicit Chain-of-Thought (CoT) token length at inference time. Recently, a third axis—**recurrent latent depth**—has gained prominence at frontier scale. Notably, **GLM-5.4** demonstrated that converting a middle block of layers (e.g., 28 weight-shared layers) into a **Loop Transformer** via continued training can elevate a ~750B-parameter backbone toward the effective reasoning ceiling of 2T–3T parameter models without multiplying static memory footprint.

In current production systems, looped architectures avoid instability by hard-coding a shallow, fixed number of iterations (e.g., $T=2$ passes per token). Yet the long-term promise of recurrent-depth models lies in **deep and adaptive latent reasoning**: allowing a model to dynamically allocate $T = 8, 16, 32,$ or $64+$ internal loop iterations to harder tokens or multi-step logical subproblems before emitting an output token.

When a Looped Transformer is actually unrolled to $T_{\text{test}} \gg T_{\text{train}}$, however, three interlocking failure modes arise:

1. **Marathon Drift and Overthinking Degradation.** In a standard residual Looped Transformer $h^{(t+1)} = h^{(t)} + f_\theta(h^{(t)}, x)$, once the model reaches the correct solution around $t \approx T_{\text{train}}$, the weight-shared block $f_\theta$ does not naturally output zero. Instead, it continues emitting a non-vanishing residual vector aligned with a dominant drift direction. Consequently, $\|h^{(t)}\|_2$ grows linearly with $t$, progressively drowning out the fixed-norm input injection $x$ inside pre-norm layers (`LayerNorm(h + W_inj x)`) and eroding accuracy.
2. **Representation (Effective Rank) Collapse.** Repeatedly applying the same attention-and-FFN operator acts as a nonlinear power iteration, compressing distinct token representations into a low-dimensional subspace. As effective rank collapses, the model loses the fine-grained distinctions required to separate competing hypotheses or graph basins.
3. **Meta-Observer Collapse (The "Active Judge" Trap).** A tempting architectural fix is to attach a higher-level learned observer—an *active meta-controller* such as a halting predictor or per-dimension sigmoid meta-gate $g_\psi(h^{(t)}, u^{(t)})$—to monitor the loop and suppress redundant updates. However, this introduces a circular vulnerability: **who watches the watchman?** Because $g_\psi$ is trained only on hidden-state distributions encountered at $t \le T_{\text{train}}$, its predictions become miscalibrated once $h^{(t)}$ drifts out-of-distribution at $t \gg T_{\text{train}}$. Rather than halting runaway drift, the active observer collapses alongside the loop—in our experiments, producing *higher* norm variance and *worse* rank collapse than having no observer at all.

### Our Contribution: Passive Electromagnetic Induction in Latent Space

In classical physics, **Lenz's Law** stabilizes dynamical systems without any central intelligent judge: *an induced electromagnetic field always opposes the **change** in magnetic flux that produces it, never the steady state itself.*

We translate this principle directly into the geometry of Looped Transformers. Rather than learning an active policy that decides when to stop or steer, we embed the recurrent block inside a strictly **passive inductive field**:

* **DC vs. AC Separation:** Steady, bounded forward reasoning ("DC current") inside the equilibrium shell experiences **strictly zero** inductive resistance. Unbounded radial expansion or high-frequency back-and-forth oscillation ("flux surge / AC limit cycles") automatically induces opposing back-EMF and eddy damping.
* **Passivity Eliminates Observer Collapse:** Because a passive operator can never inject exogenous energy into the latent trajectory ($\|v^{(t)}\|_2 \le \|u^{(t)}\|_2$), it cannot hallucinate destabilizing control signals when extrapolated $10\times$ beyond training depth.
* **Skew-Symmetric Deflection Preserves Rank:** When AC limit-cycle reversals occur, an exact rank-2 skew-symmetric magnetic generator ($\mathbf{B}^\top = -\mathbf{B}$) rotates momentum orthogonally in $\mathrm{SO}(d)$, escaping 1D ping-pong traps without crushing hidden-state norm or rank.

---

## 2. Related Work

### 2.1 Looped and Recurrent-Depth Transformers
Weight-sharing across depth in Transformers dates back to **Universal Transformers** (Dehghani et al., 2018), which paired a recurrent Transformer block with **Adaptive Computation Time (ACT)** (Graves, 2016) to dynamically halt per-token computation. Subsequent work such as **PonderNet** (Banino et al., 2021) reformulated halting as a probabilistic geometric process to stabilize gradient flow. More recently, **Looped Transformers** have been studied as programmable iterative computers (Giannou et al., 2023), length-generalizing algorithmic reasoners (Yang et al., 2024; Fan et al., 2024), and latent-thought test-time scaling architectures (Geiping et al., 2025; Saunshi et al., 2025). At frontier commercial scale, **GLM-5.4** (Z.ai, 2026) demonstrated that adapting a pretrained base backbone into a looped architecture via continued training with per-token gating and hybrid KV-cache reuse achieves substantial reasoning gains per parameter.

A recurring limitation across learned-halting methods (ACT, PonderNet, learned meta-gates) is **extrapolation brittleness**: halting probabilities or gates trained at shallow depths frequently miscalibrate when unrolled to much larger test-time compute budgets. Our work sidesteps learned halting altogether by replacing active gating with a parameter-free passive dynamical constraint.

### 2.2 Deep Equilibrium and Energy-Based Models
**Deep Equilibrium Models (DEQs)** (Bai et al., 2019) treat infinite-depth weight-tied networks as root-finding problems $h^* = f_\theta(h^*, x)$ solved via quasi-Newton or Broyden iterations. While theoretically elegant, unconstrained DEQs frequently suffer from solver instability, diverging fixed-point iterations, and high sensitivity to Jacobian spectral radius; **Monotone Operator Equilibrium Networks** (Winston & Kolter, 2020) guarantee convergence by constraining layer weights to monotone operators, at the cost of restricting standard Transformer expressivity. Our Lenz Inductive Field achieves asymptotic fixed-point stabilization *without* constraining the internal weights of the Transformer block $f_\theta$ and *without* requiring implicit differentiation.

### 2.3 Physics-Inspired and Structure-Preserving Neural Dynamics
Viewing residual networks as discrete-time dynamical systems (**Neural ODEs**, Chen et al., 2018) has inspired a rich family of geometry-preserving architectures. **Hamiltonian Neural Networks** (Greydanus et al., 2019) and symplectic integrators conserve phase-space energy, while **Orthogonal and Unitary RNNs** (Arjovsky et al., 2016; Lezcano-Casado & Martínez-Rubio, 2019) employ skew-symmetric parameterizations $\exp(\mathbf{B})$ with $\mathbf{B}^\top = -\mathbf{B}$ to eliminate vanishing and exploding gradients. Similarly, **passivity-based control** (Khalil, 2002) is a foundational tool in robotics and power electronics for guaranteeing Lyapunov stability under unmodeled disturbances. Our work bridges these traditions into Looped Transformers by combining *dissipative* radial back-EMF containment with *energy-conserving* skew-symmetric magnetic deflection.

---

## 3. Method: The Lenz Inductive Field

### 3.1 Baseline Looped Dynamics and the Active Meta-Observer

Let $x = \text{Prelude}(\text{input}) \in \mathbb{R}^{N \times d}$ denote the initial token representations produced by a prelude encoder, and let $f_\theta(h, x)$ denote a weight-shared Transformer block with input injection (anchoring every loop iteration to the original problem $x$).

1. **Standard Looped Transformer (Baseline):**
   $$h^{(0)} = x, \qquad u^{(t)} = f_\theta(h^{(t)}, x), \qquad h^{(t+1)} = h^{(t)} + u^{(t)}$$
2. **Active Meta-Gate (Learned Observer Baseline):**
   $$g^{(t)} = \sigma\!\left(W_2\,\mathrm{GELU}\!\left(W_1 [h^{(t)} \,\|\, u^{(t)}]\right)\right), \qquad h^{(t+1)} = h^{(t)} + g^{(t)} \odot u^{(t)}$$
   Here $g_\psi$ acts as a learned per-dimension meta-observer attempting to regulate updates based on the current state $h^{(t)}$ and proposed update $u^{(t)}$.

### 3.2 Latent Magnetic Flux and Orthogonal Decomposition

We view the input-anchored representation $x$ as the origin of the reasoning manifold for the current problem instance. At loop step $t$, we define the **latent magnetic flux vector** as the radial excursion of the hidden state from its input anchor:

$$r^{(t)} = h^{(t)} - x, \qquad \hat{r}^{(t)} = \frac{r^{(t)}}{\|r^{(t)}\|_2 + \epsilon}, \qquad \phi^{(t)} = \frac{\|r^{(t)}\|_2}{R_0}$$

where $R_0 > 0$ is the characteristic containment radius (matching the natural equilibrium excursion scale of the looped core) and $\phi^{(t)} \ge 0$ is the dimensionless flux magnitude.

Given the raw update $u^{(t)} = f_\theta(h^{(t)}, x)$, we orthogonally decompose it into a **radial (flux-expanding)** component parallel to $\hat{r}^{(t)}$ and a **tangential (manifold-preserving)** component orthogonal to $\hat{r}^{(t)}$:

$$u_{\text{rad}}^{(t)} = \langle u^{(t)}, \hat{r}^{(t)} \rangle\, \hat{r}^{(t)}, \qquad u_{\text{tan}}^{(t)} = u^{(t)} - u_{\text{rad}}^{(t)}$$

Notice the geometric meaning of this split:
* $\langle u^{(t)}, \hat{r}^{(t)} \rangle > 0$ corresponds to **outward flux expansion** ($\frac{d\phi}{dt} > 0$), which drives runaway norm growth and washes out $x$.
* $\langle u^{(t)}, \hat{r}^{(t)} \rangle \le 0$ corresponds to **inward restorative motion**, moving back toward the input-anchored manifold.
* $u_{\text{tan}}^{(t)}$ corresponds to **angular/semantic reconfiguration** along the constant-radius shell (e.g., updating a node's inferred sink identity without inflating norm).

### 3.3 Mechanism 1: Radial Back-EMF Containment (Meissner Barrier)

Analogous to the Meissner effect and Tokamak magnetic confinement, we define a smooth excess-flux coordinate past an inner zero-interference threshold $\phi_0 \in (0, 1)$ (we use $\phi_0 = 0.85$):

$$\xi^{(t)} = \mathrm{ReLU}\!\left(\phi^{(t)} - \phi_0\right)$$

and apply exponential passive back-EMF attenuation:

$$\alpha_{\text{rad}}(\xi) = \exp\!\left(-\kappa_{\text{emf}}\, \xi^2\right), \qquad \alpha_{\text{tan}}(\xi) = \exp\!\left(-\kappa_{\text{tan}}\, \xi^2\right)$$

$$u_{\text{cont}}^{(t)} = \begin{cases} \alpha_{\text{rad}}(\xi^{(t)})\, u_{\text{rad}}^{(t)} + \alpha_{\text{tan}}(\xi^{(t)})\, u_{\text{tan}}^{(t)}, & \text{if } \langle u^{(t)}, \hat{r}^{(t)} \rangle > 0 \\[4pt] u_{\text{rad}}^{(t)} + \alpha_{\text{tan}}(\xi^{(t)})\, u_{\text{tan}}^{(t)}, & \text{if } \langle u^{(t)}, \hat{r}^{(t)} \rangle \le 0 \end{cases}$$

with $\kappa_{\text{emf}} > \kappa_{\text{tan}} > 0$ (e.g., $\kappa_{\text{emf}} = 3.5, \kappa_{\text{tan}} = 1.8$). This asymmetric structure enforces three desirable properties:
1. **Strict Zero-Interference Interior:** Whenever $\|h^{(t)} - x\|_2 \le \phi_0 R_0$, $\xi^{(t)} = 0$ and therefore $\alpha_{\text{rad}} = \alpha_{\text{tan}} = 1$. The Transformer block operates completely untouched during early reasoning steps.
2. **One-Way Radial Valve:** Inward motion ($\langle u, \hat{r} \rangle \le 0$) is never attenuated, while outward drift hits an exponentially stiffening back-EMF wall.
3. **Preserved Tangential Refinement:** Because $\kappa_{\text{tan}} < \kappa_{\text{emf}}$, radial expansion is halted *first*, giving tangential semantic updates a clean window to finish converging before smoothly damping to a fixed point.

### 3.4 Mechanism 2: AC Eddy-Current Damping and Skew-Symmetric Magnetic Steering

While radial back-EMF arrests unbounded DC drift, recurrent dynamics can also enter **high-frequency AC limit cycles**—oscillating back and forth between two conflicting states ($v^{(t)} \approx -v^{(t-1)}$) without increasing $\|r^{(t)}\|_2$.

Let $v^{(t-1)} = h^{(t)} - h^{(t-1)}$ be the previous step's latent velocity ("current"). We define the **cross-step flux reversal index**:

$$\rho^{(t)} = \mathrm{ReLU}\!\left(-\frac{\langle u_{\text{cont}}^{(t)}, v^{(t-1)} \rangle}{\|u_{\text{cont}}^{(t)}\|_2 \|v^{(t-1)}\|_2 + \epsilon}\right) \in [0, 1]$$

* **Steady forward reasoning ("DC"):** $\langle u_{\text{cont}}^{(t)}, v^{(t-1)} \rangle \ge 0 \implies \rho^{(t)} = 0$. Both eddy damping and magnetic deflection vanish identically.
* **Oscillatory reversal ("AC"):** $\rho^{(t)} > 0$. We compute the discrete acceleration $a^{(t)} = u_{\text{cont}}^{(t)} - v^{(t-1)}$ and apply bounded **eddy-current damping**:

$$u_{\text{damp}}^{(t)} = u_{\text{cont}}^{(t)} - \gamma\, \rho^{(t)} \frac{\|a^{(t)}\|_2}{\|a^{(t)}\|_2 + \tau}\, a^{(t)}$$

To prevent eddy damping from merely crushing the state onto a degenerate line, we apply an **exact skew-symmetric magnetic rotation** in the 2D plane spanned by $\hat{v} = \frac{v^{(t-1)}}{\|v^{(t-1)}\|_2 + \epsilon}$ and the orthogonal component $\hat{u}_\perp = \frac{u_{\text{damp}}^{(t)} - \langle u_{\text{damp}}^{(t)}, \hat{v} \rangle \hat{v}}{\|u_{\text{damp}}^{(t)} - \langle u_{\text{damp}}^{(t)}, \hat{v} \rangle \hat{v}\|_2 + \epsilon}$.

Define the rank-2 skew-symmetric magnetic field generator:

$$\mathbf{B}^{(t)} = \hat{u}_\perp \hat{v}^\top - \hat{v} \hat{u}_\perp^\top, \qquad (\mathbf{B}^{(t)})^\top = -\mathbf{B}^{(t)}$$

With rotation angle $\theta^{(t)} = \beta \rho^{(t)}$, the matrix exponential $\exp(\theta^{(t)} \mathbf{B}^{(t)}) \in \mathrm{SO}(d)$ acts on $u_{\text{damp}}^{(t)}$ in closed form as an exact $O(d)$ Givens rotation without materializing any $d \times d$ matrix:

$$v^{(t)} = \left(p \cos\theta^{(t)} - q \sin\theta^{(t)}\right)\hat{v} + \left(p \sin\theta^{(t)} + q \cos\theta^{(t)}\right)\hat{u}_\perp$$

where $p = \langle u_{\text{damp}}^{(t)}, \hat{v} \rangle$ and $q = \|u_{\text{damp}}^{(t)} - p \hat{v}\|_2$. Finally, the hidden state advances via $h^{(t+1)} = h^{(t)} + v^{(t)}$.

---

## 4. Theoretical Analysis

We establish three elementary but crucial properties explaining why Lenz-Looped dynamics avoid both runaway drift and Meta-Observer Collapse.

### Proposition 1 (Strict Zero-Interference Expressivity)
*If a latent trajectory stays within the equilibrium shell $\|h^{(t)} - x\|_2 \le \phi_0 R_0$ and moves without directional reversal ($\langle u^{(t)}, v^{(t-1)} \rangle \ge 0$), then the Lenz-Looped update $v^{(t)}$ is algebraically identical to the unconstrained Looped Transformer update $u^{(t)}$.*

**Proof.** When $\|r^{(t)}\|_2 \le \phi_0 R_0$, $\xi^{(t)} = \mathrm{ReLU}(\phi^{(t)} - \phi_0) = 0$, giving $\alpha_{\text{rad}}(0) = \alpha_{\text{tan}}(0) = 1$ and $u_{\text{cont}}^{(t)} = u^{(t)}$. When $\langle u^{(t)}, v^{(t-1)} \rangle \ge 0$, $\rho^{(t)} = 0$, so the eddy-damping coefficient vanishes ($u_{\text{damp}}^{(t)} = u^{(t)}$) and $\theta^{(t)} = \beta \cdot 0 = 0$, yielding $\exp(0 \cdot \mathbf{B}^{(t)}) = I$ and $v^{(t)} = u^{(t)}$. $\blacksquare$

### Proposition 2 (Exact Norm Preservation of Skew-Symmetric Steering & Passivity)
*For any $u_{\text{damp}}^{(t)} \in \mathbb{R}^d$ and angle $\theta^{(t)} \in \mathbb{R}$, the magnetic steering step satisfies $\|v^{(t)}\|_2 = \|u_{\text{damp}}^{(t)}\|_2$. Moreover, when $\rho^{(t)} = 0$ (pure radial containment), the operator is strictly passive:*

$$\|v^{(t)}\|_2 \le \|u^{(t)}\|_2$$

**Proof.** Since $\hat{v}$ and $\hat{u}_\perp$ are orthonormal by construction, the 2D rotation satisfies:

$$\|v^{(t)}\|_2^2 = (p\cos\theta - q\sin\theta)^2 + (p\sin\theta + q\cos\theta)^2 = p^2 + q^2 = \|u_{\text{damp}}^{(t)}\|_2^2$$

For radial containment, $u_{\text{rad}}^{(t)} \perp u_{\text{tan}}^{(t)}$ and $\alpha_{\text{rad}}, \alpha_{\text{tan}} \in (0, 1]$, hence:

$$\|u_{\text{cont}}^{(t)}\|_2^2 \le \|u_{\text{rad}}^{(t)}\|_2^2 + \|u_{\text{tan}}^{(t)}\|_2^2 = \|u^{(t)}\|_2^2$$

Thus, the containment field can never amplify out-of-distribution hidden-state updates. $\blacksquare$

### Proposition 3 (Sub-Logarithmic Radial Boundedness vs. Linear Drift)
*Assume the Transformer block outputs are uniformly bounded, $\|u^{(t)}\|_2 \le M$ (which holds automatically in pre-norm Transformers due to LayerNorm + bounded linear weights). Whereas a standard residual loop admits linear norm divergence $\|r^{(t)}\|_2 = \Theta(t)$, the radial Meissner barrier guarantees that radial excursion grows at most sub-logarithmically:*

$$\|r^{(t)}\|_2 \le R_0 \left(\phi_0 + \sqrt{\frac{1}{\kappa_{\text{emf}}} \ln\!\left(1 + \frac{c M}{R_0}\, t\right)}\right)$$

*and the step velocity decays asymptotically to zero ($\|v^{(t)}\|_2 \to 0$ as $\phi^{(t)}$ grows).*

**Proof sketch.** Consider the continuous-time envelope for outward radial growth $\frac{d\xi}{dt} \le \frac{M}{R_0} \exp(-\kappa_{\text{emf}} \xi^2)$. Since $\exp(\kappa_{\text{emf}} \xi^2) \ge 1 + \kappa_{\text{emf}} \xi^2$ and in fact grows super-exponentially compared to linear $\xi$, integrating $\int_0^{\xi(t)} e^{\kappa_{\text{emf}} s^2} ds \le \frac{M}{R_0} t$ yields $\xi(t) = O(\sqrt{\ln t})$. Plugging $\xi(t)$ back into $\alpha_{\text{rad}}$ and $\alpha_{\text{tan}}$ forces both radial and tangential velocities to vanish as $t$ increases, creating a self-stabilizing containment plateau. $\blacksquare$

### Why Active Meta-Observers Collapse Out-of-Distribution
In contrast, consider an active meta-gate $g_\psi(h^{(t)}, u^{(t)}) = \sigma(\text{MLP}([h^{(t)} \| u^{(t)}]))$ trained only on $t \in \{1, \dots, T_{\text{train}}\}$. During training, $\|h^{(t)}\|_2$ remains within a compact ball $B(0, R_{\text{train}})$. When unrolled to $t \gg T_{\text{train}}$, even a small residual leak $g_\psi \approx \varepsilon > 0$ causes $\|h^{(t)}\|_2$ to exit $B(0, R_{\text{train}})$. Once $h^{(t)}$ leaves the training distribution, the linear layers inside $g_\psi$ extrapolate linearly with $\|h^{(t)}\|_2$, saturating sigmoid units arbitrarily toward $0$ or $1$ depending on random weight alignment—producing **Observer Collapse**: high cross-seed variance and failure to brake runaway drift.

---

## 5. Drop-In PyTorch Implementation

The entire `LenzInductiveField` module requires **0 learned parameters** and executes in $O(d)$ per token:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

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

        # 2. AC Eddy-Current Damping + Exact O(d) Skew-Symmetric Deflection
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

## 6. Experiments

### 6.1 Benchmark Design: 4-Sink Fixed-Point Functional Graph Reachability

To isolate latent-loop dynamics cleanly from confounding tokenization or pretraining artifacts, we design a controlled iterative fixed-point reasoning benchmark: **4-Sink Functional Graph Sink Reachability**.

* **Task Formulation:** Each input instance is a directed functional graph over $N = 16$ nodes, where every node $i \in \{0, \dots, 15\}$ has a single outgoing pointer $\text{next}[i] \in \{0, \dots, 15\}$. Four distinct nodes are absorbing sinks ($\text{next}[s] = s$), and the remaining 12 nodes form directed trees of depth $1\text{–}5$ leading into one of the 4 sinks. For every node $i$ simultaneously, the model must output its absorbing fixed point $f^{(\infty)}(i)$.
* **Why This Task?** It mirrors the exact computational structure of latent fixed-point reasoning: the network must iteratively propagate pointer identities across hops until reaching a sink, and then **hold that fixed point stably** without drifting or collapsing even if test-time compute continues looping for $T = 64$ iterations.

### 6.2 Architecture, Training, and Evaluation Metrics

| Component | Configuration |
| :--- | :--- |
| Backbone | Prelude MLP + 1 Weight-Shared Transformer Block (Pre-Norm, Input Injection) + Coda Readout |
| Hidden Dim / Heads / FFN | $d_{\text{model}} = 64$, $4$ attention heads, $d_{\text{ff}} = 128$ |
| Optimizer & Schedule | AdamW ($\text{lr}=3\times 10^{-3}$, weight decay $10^{-2}$, grad clip $1.0$), CosineAnnealingLR |
| Training Budget | 600 steps, batch size 128, randomized loop depth $T_{\text{train}} \in \{4, 5, 6\}$ |
| Seeds & Test Set | 3 seeds (`42, 123, 777`), 512 held-out graphs evaluated across $T = 1, \dots, 64$ |
| Extra Parameters | Baseline: `0` \| Active Meta-Gate: `12,416` \| Lenz-Looped: **`0`** |

We track four diagnostic quantities at every iteration $t \in \{1, \dots, 64\}$:
1. **Clean Overthinking Accuracy:** Exact sink prediction accuracy on clean 4-sink test graphs.
2. **Perturbed-Loop Accuracy (Passivity Stress Test):** Exact sink accuracy when i.i.d. Gaussian noise $\epsilon^{(t)} \sim \mathcal{N}(0, 1.5^2 I)$ is injected into $u^{(t)}$ at every loop step—directly probing Lyapunov stability under continuous perturbations.
3. **Latent State Norm & Velocity:** Mean $\|h^{(t)}\|_2$ and step displacement $\|v^{(t)}\|_2 = \|h^{(t)} - h^{(t-1)}\|_2$.
4. **Representation Effective Rank** (Roy & Vetterli, 2007): Let $\sigma_1 \ge \dots \ge \sigma_N$ be the singular values of the mean-centered token matrix $H^{(t)} \in \mathbb{R}^{N \times d}$ and $p_i = \sigma_i / \sum_j \sigma_j$; then $\mathrm{EffRank}(H^{(t)}) = \exp\!\left(-\sum_i p_i \log p_i\right)$. Higher values indicate richer, non-collapsed token representations.

### 6.3 Main Quantitative Results

| Model | $T=6$ Acc | $T=16$ Acc | $T=32$ Acc | $T=64$ Acc | $T=64$ Perturbed Acc | $T=64$ Norm $\downarrow$ | $T=64$ Velocity $\downarrow$ | $T=64$ Eff. Rank $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard Looped (Baseline)** | $1.000 \pm .000$ | $0.983 \pm .002$ | $0.806 \pm .005$ | $0.666 \pm .007$ | $0.444 \pm .009$ | $759.8 \pm 6.9$ | $13.37 \pm 0.17$ | $4.67 \pm 0.16$ |
| **Active Meta-Gate (Observer)** | $1.000 \pm .000$ | $0.980 \pm .003$ | $0.837 \pm .010$ | $0.700 \pm .004$ | $0.529 \pm .011$ | $790.0 \pm 18.1$ | $14.03 \pm 0.42$ | $4.36 \pm 0.15$ |
| **Lenz-Looped (Ours)** | **$1.000 \pm .000$** | **$1.000 \pm .000$** | **$0.984 \pm .004$** | **$0.906 \pm .008$** | **$0.543 \pm .018$** | **$86.1 \pm 0.1$** | **$0.34 \pm 0.01$** | **$7.25 \pm 0.27$** |

*Table 1: Mean $\pm$ std across 3 random seeds (512 test graphs each). All three models achieve 100.0% accuracy at $T_{\text{train}}=6$, but diverge sharply when unrolled to $T=16\text{–}64$.*

![Overthinking Stability and Perturbed-Loop Stability](fig1_stability_and_extrapolation.png)
*Figure 1: (a) On clean 4-sink graphs, Standard Looped collapses to 66.6% and Active Meta-Gate collapses to 70.0% by $T=64$, whereas Lenz-Looped stays at **100.0%** through $T=16$, **98.4%** at $T=32$ (+17.8 pts), and **90.6%** at $T=64$ (+24.0 pts). (b) Under continuous step-wise perturbation ($\sigma=1.5$), Active Meta-Gate initially benefits from extra learned parameters near $T_{\text{train}}=6$, but continues decaying while Lenz-Looped flattens out and overtakes it past $T=42$ (54.3% vs. 52.9% Active Meta-Gate vs. 44.4% Baseline at $T=64$).*

![Latent Space Dynamics](fig2_latent_dynamics.png)
*Figure 2: Latent space diagnostics across $t=1\dots 64$. (a) Baseline and Active Meta-Gate exhibit linear norm explosion ($\sim 760\text{–}790$), whereas Lenz-Looped saturates into a rock-solid containment plateau ($86.1 \pm 0.1$). (b) Step velocity stays pinned at $13.4\text{–}14.0$/step forever in both baselines (runaway marathon drift), while Lenz-Looped peaks during active reasoning ($t=1\dots 5$) and decays passively by **$39.3\times$** to $0.34$. (c) Effective rank collapses to $4.36\text{–}4.67$ in baselines (Active Meta-Gate collapses worst), while Lenz-Looped preserves $7.25$ effective rank (higher than its own $T=6$ rank of $7.10$).*

### 6.4 Empirical Analysis & Ablation Insights

Our development and ablation experiments uncovered four concrete empirical lessons:

1. **Direct Confirmation of Meta-Observer Collapse.** Adding 12,416 extra learned parameters for `Active Meta-Gate` fails to prevent OOD runaway drift: at $T=64$, its mean norm ($790.0$), norm std ($\pm 18.1$), runaway velocity ($14.03$), and effective-rank collapse ($4.36$) are all *strictly worse* than the vanilla uncontrolled baseline ($759.8$, $\pm 6.9$, $13.37$, $4.67$).
2. **Asymptotic Passivity Crossover Under Noise.** Figure 1(b) reveals a striking crossover: at $T=6$ (in-distribution), `Active Meta-Gate` temporarily achieves higher noisy accuracy (90.2% vs. 77.7%) because its extra MLP gate learns local noise filtering around training trajectories. However, as $T$ increases past $T=42$, the active observer degrades continuously while the passive Lenz field stabilizes and overtakes it—demonstrating the classic control-theoretic advantage of passivity in the asymptotic regime.
3. **Ablation 1 — AC-Only Induction Fails on DC Radial Drift.** An early ablation that activated Lenz damping *solely* on directional reversals ($\rho^{(t)} > 0$) yielded $\rho^{(t)} \approx 0.0$ across all 64 steps and matched baseline norm explosion ($\sim 840$). This proved that the primary deep-loop failure mode in pre-norm Looped Transformers is **unbounded radial DC drift** ($\cos(v^{(t)}, v^{(t-1)}) \approx +1$), making radial back-EMF containment indispensable.
4. **Ablation 2 — Perpetual Magnetic Spin Creates Artificial Limit Cycles.** In a second ablation where suppressed radial energy was continuously converted into tangential rotation even when $\rho^{(t)} = 0$, the hidden state remained tightly bounded ($\|h^{(64)}\|_2 \approx 39.8$) with exceptionally high effective rank ($\approx 14.3$), **yet clean accuracy plunged to 28.6%**. Physically, this reproduced the textbook behavior of a charged particle in a static uniform magnetic field: perpetual circular cyclotron motion that rotated the latent representation off the readout hyperplane. Restricting skew-symmetric deflection strictly to $\rho^{(t)} > 0$ resolved this completely.

---

## 7. Discussion: Scaling to Frontier Looped LLMs

How could a passive Lenz Inductive Field be integrated into billion-scale Looped Transformers such as **GLM-5.4** during continued-training loop adaptation?

1. **Scale-Invariant Containment Radius:** Rather than setting a fixed scalar $R_0$, large-scale models can define the characteristic radius dynamically per token relative to the prelude anchor norm:
   $$R_0(x_i) = c \cdot \|x_i\|_2$$
   where $c$ (e.g., $c \approx 4\text{–}6$) is a dimensionless geometric ratio. This makes the Meissner barrier invariant to hidden dimension $d$ and LayerNorm scale.
2. **Zero KV-Cache Overhead:** Because `LenzInductiveField` operates purely pointwise on the residual stream $(u^{(t)}, h^{(t)}, x, v^{(t-1)})$ in $O(d)$ time, it requires storing only one extra tensor ($v^{(t-1)}$) during the forward pass and is completely orthogonal to sparse attention index reuse and hybrid KV caching.
3. **Adaptive Early-Exit Trigger for Free:** As shown in Figure 2(b), Lenz-Looped velocity $\|v^{(t)}\|_2$ naturally decays toward zero once a token settles inside its containment basin. Thus $\|v^{(t)}\|_2 < \delta$ provides a calibration-free, passive stopping criterion for adaptive compute allocation without training a brittle halting head.

---

## 8. Limitations and Future Work

* **Task Scale:** Our empirical verification uses a synthetic 16-node graph benchmark ($d=64$). While ideal for isolating latent-space dynamical laws across 64 unrolled iterations, validating Lenz containment on large-scale language modeling, mathematical reasoning, and repository-level coding benchmarks remains essential future work.
* **Multi-Phase "Aha!" Transitions:** Because strong passive damping resists abrupt late-stage excursions, tasks that require a sudden qualitative paradigm shift after dozens of quiet iterations may benefit from pairing passive Lenz containment with **external deterministic verifiers** (e.g., compiler feedback or formal proof checkers) that reset the anchor $x$ when a branch fails.
* **Learnable Physical Constants:** While we kept $(\kappa_{\text{emf}}, \kappa_{\text{tan}}, \gamma, \beta)$ fixed to prove zero-parameter passivity, constraining them to positive intervals (e.g., via softplus) could allow per-layer tuning while preserving all theoretical passivity guarantees.

---

## 9. Conclusion

As AI architectures evolve from static feed-forward stacks toward deep recurrent-depth reasoning, stability can no longer be left solely to heuristic halting heads or fixed shallow loop counts. By replacing active learned meta-observers with a strictly **passive Lenz Inductive Field**, we demonstrate that Looped Transformers can sustain $10\times$ depth extrapolation with bounded latent norms, $39\times$ lower drift velocity, preserved effective rank, and +24 percentage points higher deep-loop accuracy—without adding a single learned observer parameter.

---

## References

1. Arjovsky, M., Shah, A., & Bengio, Y. (2016). *Unitary Evolution Recurrent Neural Networks*. ICML.
2. Bai, S., Kolter, J. Z., & Koltun, V. (2019). *Deep Equilibrium Models*. NeurIPS.
3. Banino, A., Balaguer, J., & Blundell, C. (2021). *PonderNet: Learning to Ponder*. ICML Workshop on Automated Machine Learning.
4. Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018). *Neural Ordinary Differential Equations*. NeurIPS.
5. Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., & Kaiser, Ł. (2018). *Universal Transformers*. ICLR.
6. Fan, Y., Du, Y., Ramchandran, K., & Lee, K. (2024). *Looped Transformers for Length Generalization*. arXiv preprint.
7. Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. arXiv preprint.
8. Giannou, A., Rajput, S., Sohn, J., Lee, K., Lee, J. D., & Papailiopoulos, D. (2023). *Looped Transformers as Programmable Computers*. ICML.
9. Graves, A. (2016). *Adaptive Computation Time for Recurrent Neural Networks*. arXiv:1603.08983.
10. Greydanus, S., Dzamba, M., & Yosinski, J. (2019). *Hamiltonian Neural Networks*. NeurIPS.
11. Khalil, H. K. (2002). *Nonlinear Systems* (3rd ed.). Prentice Hall.
12. Lezcano-Casado, M., & Martínez-Rubio, D. (2019). *Cheap Orthogonal Constraints in Neural Networks: A Simple Parametrization of the Orthogonal and Unitary Group*. ICML.
13. Roy, O., & Vetterli, M. (2007). *The Effective Rank: A Measure of Effective Dimensionality*. EUSIPCO.
14. Saunshi, N., Dikkala, N., Li, Z., Kumar, S., & Reddi, S. J. (2025). *Reasoning with Latent Thoughts: On the Power of Looped Transformers*. ICLR.
15. Winston, E., & Kolter, J. Z. (2020). *Monotone Operator Equilibrium Networks*. NeurIPS.
16. Yang, L., Lee, K., Nowak, R., & Papailiopoulos, D. (2024). *Looped Transformers are Better at Learning Learning Algorithms*. ICLR.
17. Z.ai (Zhipu AI). (2026). *GLM-5.4 Technical Release: Generalized Coding with Loop Transformer Architecture*.

---

## Citation

```bibtex
@misc{dgy2026lenzlooped,
  title  = {Lenz-Looped Transformers: Preventing Latent Drift, Limit Cycles, and Meta-Observer Collapse via Passive Inductive Fields},
  author = {dgy-github},
  year   = {2026},
  url    = {https://github.com/dgy-github/lenz-looped-transformer}
}
```

## Reproducibility

```bash
pip install -r requirements.txt
python run_experiment.py
python plot_results.py
```
