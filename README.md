# Do Looped Transformers Need Lenz's Law?

A physics-inspired, parameter-free "passive containment field" for deep latent loops in Looped Transformers,
tested honestly against simple baselines on two toy tasks.

> [!IMPORTANT]
> **Revised.** An earlier version claimed large wins. Those numbers came from tuning on the test set without simple baselines.
> After a rigorous re-evaluation and a pre-registered second experiment, most of those claims did not hold.
> Full details: **[PAPER.md](PAPER.md)**. Old files: [`archive_v1/`](archive_v1/).

## Results in one screen

**v2 – graph fixed-point task** (3 seeds, all methods tuned on validation, accuracy at 10× training depth):

| Standard | Learned gate | Norm clip | Step decay (1 line) | Longer training loops | **Lenz radial** | Lenz full |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 66.9% | 71.0% | 25.3% | **98.5%** | **98.6%** | 95.1% | 94.9% |

**v3 – prefix-XOR with local mixing, length extrapolation** (pre-registered, 3 seeds, score = mean whole-sequence accuracy):

| Standard | Learned gate | Longer training loops | Step decay | **Lenz radial** | Lenz full |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.438 ± 0.125 | 0.342 ± 0.041 | 0.217 ± 0.300 | 0.394 ± 0.062 | **0.587 ± 0.082** | 0.463 ± 0.059 |

Pre-registered criteria: **C1 (significant win over best baseline) failed**, **C2 (AC/magnetic part helps) failed**.

**What survives:** a passive, parameter-free constraint beats a learned active gate on both tasks, and radial containment
gave the best mean on the length-extrapolation task (not statistically significant with 3 seeds).
**What does not:** the eddy-damping / magnetic-steering part, "rank preservation ⇒ accuracy", and beating simple baselines in general.

![v3](fig_v3_prefix_xor.png)

## Next: Storage-Ring Reasoning (theory, untested)

The experiments suggest the "magnetic field" idea was aimed at the wrong target. **[THEORY.md](THEORY.md)** proposes a revised,
self-consistent framework: answers are stored as conserved circulation inside magnetically confined "pipes" (like a particle
accelerator storage ring), entered via a one-time Lenz brake, installed as a fixed scaffold in a trained model, and allowed to
twist slowly with context. It includes parameter ranges and 9 falsifiable predictions. None of it has been tested yet.

## Reproduce

```bash
pip install -r requirements.txt
python run_rigorous.py                        # v2
python run_v3.py all --lenz_grid 40,80,160    # v3 (pre-registration: PREREG_v3.md)
python plot_v23.py
```
