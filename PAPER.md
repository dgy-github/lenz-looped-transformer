# Do Looped Transformers Need Lenz's Law?

### A physics-inspired passive containment field for deep latent loops, tested against simple baselines

**Author:** dgy-github · **Status:** revised November 2026 after a rigorous re-evaluation
**Code:** [github.com/dgy-github/lenz-looped-transformer](https://github.com/dgy-github/lenz-looped-transformer)

> [!IMPORTANT]
> **Revision notice.** The first version of this write-up (v1) reported large gains. Those numbers came from
> hyperparameters tuned while looking at the test set and compared only against an untuned baseline and a learned gate.
> We later added simple baselines, tuned all methods on a separate validation set, and ran a pre-registered second experiment.
> The headline claims of v1 did not survive. This document reports what is left. The v1 files are kept in
> [`archive_v1/`](archive_v1/) for transparency.

---

## Abstract

Looped (recurrent-depth) Transformers such as GLM-5.4 reuse a weight-shared block several times per token. If you unroll
such a loop far past its training depth, the hidden state tends to drift and accuracy drops ("overthinking"). We asked whether
a parameter-free, *passive* control field inspired by Lenz's law can fix this better than a learned *active* controller.
The field has two parts: (1) **radial containment**, which brakes outward drift of $h^{(t)}$ away from the input anchor $x$,
and (2) **AC eddy damping with skew-symmetric steering**, which only fires when consecutive latent steps reverse direction.

Results from two controlled toy tasks, 3 seeds each, all methods tuned with the same budget on a validation split:

- **Graph fixed-point task (v2):** Lenz (95.1% at $T=64$) clearly beats the untreated loop (66.9%) and a learned meta-gate
  (71.0%), but **loses to two one-line baselines**: step-size decay (98.5%) and training with longer loops (98.6%).
  The AC part fired on only about 0.4% of steps and made no difference.
- **Prefix-XOR with local mixing (v3, pre-registered):** this task needs many loops and does show latent reversals.
  Radial-only Lenz had the best mean score (0.587 vs. 0.438 for the untreated loop, 0.394 for step decay), and it beat
  step decay on every seed. However, seed variance was large, so it **failed the pre-registered significance criterion (C1)**.
  The full Lenz field (with AC damping) was **worse** than radial-only, so **C2 also failed**.

**Bottom line:** "Use a passive constraint instead of a learned judge" is supported. "The magnetic and induction parts of
the design are needed" is not. Radial containment is a promising but statistically unconfirmed idea for length extrapolation.

---

## 1. Motivation

Looped Transformers update a hidden state with the same block at every step:

$$h^{(0)} = x,\qquad u^{(t)} = f_\theta(h^{(t)}, x),\qquad h^{(t+1)} = h^{(t)} + u^{(t)}.$$

When unrolled far beyond training depth, nothing forces $u^{(t)}$ to vanish once the answer is reached, so $h^{(t)}$ keeps
moving. A natural fix is a learned *active* controller (halting head or gate) that watches the loop. Such a controller is
itself trained only up to $T_{\text{train}}$, so it may miscalibrate on deep, out-of-distribution states ("observer collapse").

The idea tested here: replace the learned judge with a field that, like Lenz's law, **opposes changes rather than states**,
has no parameters, and does nothing while the trajectory is well behaved.

## 2. Method

Let $r^{(t)} = h^{(t)} - x$, $\hat r = r/\|r\|$, and split $u^{(t)}$ into a radial part $u_{\text{rad}} = \langle u,\hat r\rangle \hat r$
and a tangential part $u_{\text{tan}} = u - u_{\text{rad}}$.

**Radial containment.** With $\xi = \mathrm{ReLU}(\|r\|/R - 0.85)$:

$$u_{\text{cont}} = \begin{cases} e^{-3.5\,\xi^2}\,u_{\text{rad}} + e^{-1.8\,\xi^2}\,u_{\text{tan}} & \text{if } \langle u,\hat r\rangle > 0 \\ u_{\text{rad}} + e^{-1.8\,\xi^2}\,u_{\text{tan}} & \text{otherwise.}\end{cases}$$

Inside radius $0.85R$ it is the identity. Outside, outward motion is braked. Inward motion is never damped.

**AC eddy damping and skew-symmetric steering.** With $\rho = \mathrm{ReLU}(-\cos(u_{\text{cont}}, v^{(t-1)}))$, which is zero unless
two consecutive steps point in opposing directions, the update is damped along the acceleration $u_{\text{cont}} - v^{(t-1)}$ and then
rotated by angle $0.25\rho$ in the plane spanned by $v^{(t-1)}$ and the orthogonal part of the update. The rotation is an exact $O(d)$
Givens rotation and preserves norm. The step is $h^{(t+1)} = h^{(t)} + v^{(t)}$.

Both parts have no learned parameters. The only hyperparameter tuned below is $R$.

*Note on theory.* v1 stated "propositions" on passivity and boundedness. The rotation does preserve norm, and the containment
factors lie in $(0,1]$, so radial containment alone never increases $\|u\|$. The eddy term can increase $\|u\|$ in some cases, and
the v1 growth bound was a sketch rather than a proof. We do not claim formal guarantees beyond these elementary facts.

## 3. What went wrong in v1

| Problem in v1 | Fix |
| :--- | :--- |
| Lenz hyperparameters were changed three times after looking at test results; baselines were never tuned | Every method with a hyperparameter gets the same 3-point grid, selected on a separate validation split; the test split is touched once |
| No simple baselines | Added norm clipping, step-size decay, and training with longer loops |
| AC damping and skew steering claimed as core contributions without evidence | Measured how often they fire; ablation radial-only vs. full |
| An OOD panel that showed no difference was replaced | Reported in full below |
| "Observer collapse makes things worse than no observer" | True for norm and rank, false for accuracy (see below) |

## 4. Experiment v2: graph fixed-point task

**Task.** 16-node functional graphs with 4 absorbing sinks; predict each node's sink. Train with $T\in\{4,5,6\}$, chains of depth 1–5.
Test unrolled to $T=64$. One weight-shared pre-norm Transformer block, $d=64$, 600 steps, 3 seeds.
Script: [`run_rigorous.py`](run_rigorous.py).

| Method | Change | Acc @ $T=64$ | Noisy acc @ $T=64$ ($\sigma=1.5$) | Norm @ 64 | Eff. rank @ 64 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Standard looped | – | 66.9% | 44.4% | 760 | 4.67 |
| Active meta-gate | +12k params | 71.0% | 53.3% | 785 | 4.34 |
| Norm clipping | 1 line | 25.3% | 22.2% | 61 | 14.2 |
| Step decay $u\cdot\min(1,3/t)$ | 1 line | **98.5%** | 57.1% | 119 | 5.89 |
| Train with $T\in[4,24]$ | 1 hyperparameter | **98.6%** | **62.4%** | 763 | 3.68 |
| Lenz, radial only | ~10 lines | 95.1% | 53.8% | 63 | 7.79 |
| Lenz, full | ~30 lines | 94.9% | 55.5% | 63 | 7.72 |

On deeper out-of-distribution chains (depth 7–10), every method except norm clipping scored 99–100%.

![v2 results](fig_v2_graph.png)

**Takeaways.**
- In this task the failure is one-directional drift, not oscillation. $\rho>0$ occurred on about 0.4% of steps, so the AC part was effectively inactive.
- The task is solved in about 6 loops, so shrinking the step size costs nothing, and the one-line step-decay baseline wins.
- Higher effective rank did not mean higher accuracy: the most accurate method (longer training loops) had the lowest rank.
- The learned gate had worse norm and rank than no gate, but better accuracy.

## 5. Experiment v3: prefix-XOR with local mixing (pre-registered)

**Why this task.** It targets the two places where v2 could not test the theory.
Each loop can only mix positions $i-1, i, i+1$, so a length-$n$ string needs at least $n$ loops (no shortcut), which penalises
methods that cap effective depth. Each incoming 1-bit flips the running parity, so latent states can reverse direction.

**Setup.** Train on $n=12$ with $T\in[12,16]$; test on $n=12$ (overthinking), $n=24$ and $n=32$ (length extrapolation) up to $T=96$.
3000 training steps, 3 seeds. Primary metric: whole-sequence accuracy averaged over $T\in[n,96]$ and over the three lengths.
The protocol and success criteria were committed **before** any non-baseline run ([`PREREG_v3.md`](PREREG_v3.md), commit `716e0ce`).
Script: [`run_v3.py`](run_v3.py).

The pilot (baseline, validation split) confirmed that reversals happen: 11–13% of steps during reasoning ($T\le n$).

| Method | Selected hp | Score (mean ± std) | $n=12$ @ $T=96$ | $n=24$ @ $T=96$ | $n=32$ @ $T=96$ | Steps with $\rho>0.01$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Standard looped | – | 0.438 ± 0.125 | 68.4% | 33.8% | 6.5% | – |
| Active meta-gate | – | 0.342 ± 0.041 | 47.9% | 12.9% | 1.0% | – |
| Train with $T\in[12,40]$ | – | 0.217 ± 0.300 | 30.9% | 20.3% | 9.5% | – |
| Step decay | $T_0=8$ | 0.394 ± 0.062 | 56.3% | 18.4% | 5.4% | – |
| **Lenz, radial only** | $R=160$ | **0.587 ± 0.082** | **95.5%** | **57.0%** | **16.7%** | – |
| Lenz, full | $R=40$ | 0.463 ± 0.059 | 93.4% | 30.9% | 8.2% | 4.3% |

Per-seed scores (seeds 42 / 123 / 777): radial Lenz 0.484 / 0.684 / 0.593; standard 0.493 / 0.557 / 0.265; step decay 0.329 / 0.377 / 0.477.
Training with longer loops diverged on 2 of 3 seeds (scores ~0.004).

![v3 results](fig_v3_prefix_xor.png)

**Pre-registered verdict.**
- **C1 (Lenz beats the best non-Lenz method by more than 2× the larger std): failed.** The margin is 0.149 (radial Lenz vs. the standard loop),
  but the threshold is $2 \times 0.125 = 0.251$. Radial Lenz beat the standard loop on only 2 of 3 seeds, though it beat step decay on all 3.
- **C2 (full Lenz beats radial-only): failed.** Full Lenz was worse (0.463 vs. 0.587). It cut reversals from 11–16% to 4.4% of steps and was stable
  at the training length, but extrapolated worse. A plausible reading is that in this task reversals are the computation itself (parity flips),
  so damping them hurts. Caveat: the two variants were each tuned and ended up with different $R$ (40 vs. 160). On validation at equal $R=40$,
  full scored 0.577 and radial 0.148, so the ablation is confounded by $R$ and is not a clean test of the AC part.
- **C3 (descriptive):** the AC mechanism fired on 4.3% of reasoning steps (vs. about 0.4% in v2).

## 6. What survives and what does not

| Claim | Status |
| :--- | :--- |
| Unrolling a looped Transformer far past training depth causes drift and accuracy loss | Supported on both tasks |
| A parameter-free passive constraint beats a learned active gate | Supported on both tasks |
| A learned gate is worse than no gate ("observer collapse") | Only for norm and rank; not for accuracy |
| Radial containment helps length extrapolation more than simple baselines | Best mean on v3, but not significant under the pre-registered test |
| AC eddy damping and skew-symmetric steering are needed | Not supported (inactive on v2, harmful or confounded on v3) |
| Higher effective rank implies higher accuracy | Not supported |
| Lenz beats step-size decay / longer training in general | False on v2 |

## 7. Limitations and next steps

- Toy scale only ($d=64$, one block, synthetic tasks). Nothing here says anything about LLM-scale models.
- With 3 seeds and the variance seen in v3, the study is underpowered. The obvious next step is v3 with 10+ seeds.
- The radial-vs-full ablation should be rerun at a shared $R$.
- The original motivating case, token-level "thinking" loops in reasoning LLMs, was not tested at all.

## Reproducibility

```bash
pip install -r requirements.txt
python run_rigorous.py           # v2, ~45 min on CPU
python run_v3.py all --lenz_grid 40,80,160   # v3, ~3 h on CPU with 6 parallel workers
python plot_v23.py
```

## References

- Dehghani et al. (2018). *Universal Transformers*. ICLR 2019.
- Graves (2016). *Adaptive Computation Time for Recurrent Neural Networks*. arXiv:1603.08983.
- Banino et al. (2021). *PonderNet: Learning to Ponder*. arXiv:2107.05407.
- Bai, Kolter & Koltun (2019). *Deep Equilibrium Models*. NeurIPS.
- Bansal et al. (2022). *End-to-end Algorithm Synthesis with Recurrent Networks: Logical Extrapolation Without Overthinking*. NeurIPS.
- Giannou et al. (2023). *Looped Transformers as Programmable Computers*. ICML.
- Geiping et al. (2025). *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*. arXiv:2502.05171.
- Roy & Vetterli (2007). *The Effective Rank: A Measure of Effective Dimensionality*. EUSIPCO.
