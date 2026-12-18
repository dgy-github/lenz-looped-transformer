# Pre-registration: Training-Time JEPA Latent Fixed-Point Objective on v2 (4-Sink Graph)

Written **before** running any v2 JEPA training experiments.

## Motivation
On v3 (Prefix-XOR), training with an unsupervised JEPA-style latent fixed-point loss (`jepa_fp`, `lambda=0.5`) raised raw `Score` from `0.445` to `0.718` (`0.804` with `Capture + Halt`) and lifted OOD backbone `ever_seq_acc` on `n=32` from `0.340` to `0.822`. Meanwhile, on v2 (4-sink graph), `THEORY.md` Section 12 showed that inference-only `Capture + Halt` reaches `100.0%` on clean `T=64` graphs, **but fails under step noise (`sigma=1.5`)** because random noise breaks local cosine lock (`cap = 0.00`, falling back to `44.4%`).

Here we test whether `jepa_fp` transfers cleanly across tasks to v2 without a hand-tuned containment radius, and whether adding latent perturbation during the `K` unsupervised steps creates a contractive denoising basin that survives `sigma=1.5` test noise.

## Setup (identical to `run_rigorous.py`)
- **Task**: 4-sink functional graph (`N_NODES = 16`, `d = 64`, `4` heads, `d_ff = 128`).
- **Training**: `TRAIN_STEPS = 600`, `BATCH = 128`, `T_train in [4, 6]`, `AdamW(lr=3e-3, weight_decay=1e-2)`, cosine LR to `3e-4`, `grad_clip = 1.0`.
- **Splits**: Validation (`set_seed(1001)`), Test (`set_seed(2026)`), `val` tuning `seed = 0`, test `seeds = [42, 123, 777]`, evaluated up to `MAX_LOOPS = 64` on:
  1. `clean` (`depth 1..5`),
  2. `noisy` (`depth 1..5`, per-step noise `NOISE_STD = 1.5`, `torch.manual_seed(9999)`),
  3. `ood_deep` (`depth 7..10`, nodes with `dep >= 7`).
- Both **Raw** (untreated inference) and **`+ Capture & Halt`** (`tau_cos=0.95, tau_p=0.90, K=2` from `results_capture_torque.json`) are evaluated.

## Methods Compared (6 methods, identical inference `LoopModel` parameter count)
1. `baseline`: Standard cross-entropy at `T in [4, 6]`.
2. `ce_extra_k`: Fair unroll-depth ablation — `T + K` (`K=4`), `CE(h_T, y) + mean_{k=1..4} CE(h_{T+k}, y)`.
3. `lenz_radial`: `hp = 30.0` (pre-registered best v2 hp from `results_rigorous.json`).
4. `jepa_fp`: `CE(h_T, y) + lam * mean_{k=1..4} MSE(coda_norm(h_{T+k}), sg(coda_norm(h_T)))`, `lam in {0.5, 2.0}` tuned on `val seed=0` by `selection_score` (mean clean acc over `T = 6..64`).
5. `jepa_fp_noisy`: Contractive-basin variant — same as `jepa_fp`, except during the `K=4` unsupervised steps Gaussian noise `eps ~ N(0, 0.5^2)` is added to `u` (`h = h + core(h, x) + eps`) while pulling `coda_norm(h_{T+k})` toward `sg(coda_norm(h_T))` (zero extra labels), `lam in {0.5, 2.0}` tuned on `val seed=0`.
6. `jepa_pred`: Same predictor-MLP ablation as v3 (`pred_mlp(coda_norm(h_{T+k})) -> sg(coda_norm(h_T))`, discarded at inference), `lam in {0.5, 2.0}` tuned on `val seed=0`.

## Pre-registered Success Criteria (`V1–V4`, 3 test seeds)
- **V1 (Clean deep-loop drift cure)**: `jepa_fp` (raw) beats `baseline` at `clean@64` by `> 2x` larger seed std and achieves `>= 95%` clean accuracy without a hand-tuned radius.
- **V2 (Latent JEPA vs. `ce_extra_k` & `jepa_pred`)**: Directly compare `jepa_fp` against `ce_extra_k` and `jepa_pred` on `clean@64`, `noisy@64`, and `norm@64`.
- **V3 (Noise robustness at `sigma=1.5`, `T=64`)**: Test whether `jepa_fp` and especially `jepa_fp_noisy` beat `baseline` and `lenz_radial` on `noisy@64` by `> 2x` larger seed std.
- **V4 (OOD depth preservation)**: Verify `jepa_fp` and `jepa_fp_noisy` preserve `ood_deep@64 >= 0.99`.
