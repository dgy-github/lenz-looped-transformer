# Pre-registration: Global Lenz Radial + JEPA Fixed-Point Complementarity & Unified `jepa_fp_noisy` (v2 & v3)

Written **before** running the follow-up experiments, with all hyperparameters fixed strictly from prior runs (zero new tuning).

## Motivation
Our previous v2 and v3 JEPA experiments revealed an asymmetric split:
- On **v3** (Prefix-XOR), `jepa_fp (lam=0.5)` raised raw `Score` from `0.445` to `0.718` (`0.804` with `Capture + Halt`) and lifted `ever32` from `0.340` to `0.822`.
- On **v2** (4-sink graph), noise-free `jepa_fp` failed (`clean@64 = 0.417`), while adding latent step noise during the `K=4` unsupervised steps (`jepa_fp_noisy`, `sigma_train=0.5`) cured clean drift (`clean@64 = 0.995 ± 0.001`), yet still lost to `lenz_radial` under strong `sigma=1.5` test noise (`0.351` vs. `0.539`) because it lacked a global radial restoring force (`norm@64 = 523.4` vs. `63.3`).

This follow-up tests two concrete questions:
1. **Complementarity (`lenz_radial + jepa_fp[_noisy]`)**: Does combining global `lenz_radial` containment with the `jepa_fp` / `jepa_fp_noisy` attractor give both `clean@64 >= 0.99` AND `noisy@64 >= 0.54` on v2, and how does it affect v3 OOD extrapolation?
2. **Unified recipe (`jepa_fp_noisy` on v3)**: Does the `jepa_fp_noisy` recipe that solved v2 (`0.995`) preserve or improve v3 length extrapolation (`raw >= 0.718`, `cap_halt >= 0.804`)?

## Fixed Hyperparameters (no new tuning)
- `K_EXTRA = 4`, `lam = 0.5`, `sigma_train = 0.5` (added to `u` before radial containment on the `K=4` unsupervised steps when `noisy=True`).
- v2 `lenz_radial`: `R = 30.0` (from `results_rigorous.json`).
- v3 `lenz_radial`: `R = 160.0` (from `results_v3.json`).
- Test seeds: `[42, 123, 777]`, identical splits (`set_seed(2026)`) and protocols as `run_jepa_v2.py` and `run_jepa_v3.py`.

## Methods Trained (2 new on v2, 2 new on v3; 3 seeds each)
- **v2**:
  1. `lenz_jepa_fp`: `lenz_radial (R=30.0)` + `jepa_fp (lam=0.5)`.
  2. `lenz_jepa_fp_noisy`: `lenz_radial (R=30.0)` + `jepa_fp_noisy (lam=0.5, sigma_train=0.5)`.
- **v3**:
  1. `jepa_fp_noisy`: `jepa_fp (lam=0.5)` + `sigma_train=0.5`.
  2. `lenz_jepa_fp_noisy`: `lenz_radial (R=160.0)` + `jepa_fp_noisy (lam=0.5, sigma_train=0.5)`.

## Pre-registered Success Criteria (`C1–C3`)
- **C1 (v2 complementarity)**: `lenz_jepa_fp` or `lenz_jepa_fp_noisy` achieves BOTH `clean@64 >= 0.99` AND `noisy@64 >= 0.54` (matching or beating `lenz_radial`'s `0.539`), while preserving `ood@64 >= 0.99`.
- **C2 (Unified recipe `jepa_fp_noisy` on v3)**: `jepa_fp_noisy` matches or exceeds `jepa_fp` on v3 (`raw Score >= 0.718`, `cap_halt Score >= 0.804`, `ever32 >= 0.822`).
- **C3 (v3 complementarity)**: Measure whether adding `lenz_radial (R=160.0)` helps or hurts `jepa_fp_noisy` on v3 raw `Score`, `cap_halt Score`, and `ever32`.
