# Pre-registration: Training-Time JEPA Latent Fixed-Point Objective on v3 Prefix-XOR

Written **before** running any full training experiments on the JEPA-style objectives.

## Motivation (from Tier-1 Diagnostics)
Our prior diagnostics (`results_v3_oracle_diag.json`, `results_v3_subspace_halt.json`) showed that on frozen `baseline` checkpoints:
- `baseline` itself only ever solves `59.2%` (`n=24`) and `34.0%` (`n=32`) of sequences at *any* loop step `t in [0, 95]` (`ever_seq_acc`).
- Zero-parameter `capture_both_halt` (`0.587`) and semantic-subspace halting (`0.581`) already saturate the frozen-backbone ceiling (even oracle `oracle_capture_correct` reaches `0.590`).
- Therefore, breaking the `0.59` ceiling requires improving the **training-time transition dynamics** of the looped block itself.

## Hypothesis
Training a Looped Transformer on v3 (`N_train=12`, `T_train in [12, 16]`) with an unsupervised **JEPA-style latent consistency / prediction loss** over `K = 4` extra unrolled steps (`T+1 .. T+K`) toward a stop-gradient target `sg(cn(h_T))` forces the time-invariant `LocalBlock` to learn a state-dependent fixed-point / attractor operator rather than step-counted drift, raising OOD backbone capability (`ever_seq_acc`) and whole-sequence accuracy (`Score` on `n in {12, 24, 32}`, `T up to 96`).

## Methods Compared (5 methods)
All methods share the exact `V3Model` architecture (`LocalBlock`, `D=64`, 4 heads), optimizer (`AdamW`, `lr=2e-3`, `weight_decay=1e-2`, cosine schedule to `2e-4`, `grad_clip=1.0`), `3000` steps, `BATCH=128`, `N_train=12`, `T_train in [12, 16]`, and identical inference-time parameter count:

1. `baseline`: Standard cross-entropy at `T` (reusing `v3_ckpts/baseline_seed{42,123,777}.pt`).
2. `ce_extra_k`: Fair unroll-depth ablation — unrolls `T + K` (`K=4`) steps and applies supervised cross-entropy at `T` plus mean cross-entropy over `T+1 .. T+K` (no latent MSE loss).
3. `lenz_radial`: Parameter-free radial containment (`R = 160.0`), the strongest prior training-time method on v3.
4. `jepa_fp`: `CE(h_T, y) + lam * mean_{k=1..K} MSE(cn(h_{T+k}), sg(cn(h_T)))`, with `lam in {0.5, 2.0}` tuned on `val` (`seed=0`).
5. `jepa_pred`: `CE(h_T, y) + lam * mean_{k=1..K} MSE(pred_mlp(cn(h_{T+k})), sg(cn(h_T)))`, where `pred_mlp` is a small 2-layer MLP (`Linear(D, D) -> GELU -> Linear(D, D)`) used only during training and discarded at inference, with `lam in {0.5, 2.0}` tuned on `val` (`seed=0`).

## Evaluation Protocol
- **Validation tuning (`seed=0`, `set_seed(1001)`)**: Select `lam in {0.5, 2.0}` for `jepa_fp` and `jepa_pred` by raw `Score` (mean sequence accuracy across `n in {12, 24, 32}` averaged over `T in [n, 96]`).
- **Final test (`seeds = 42, 123, 777`, `set_seed(2026)`)**: Evaluate each model both:
  1. **Raw** (untreated inference up to `T = 96`), reporting `Score`, `n12@96`, `n24@96`, `n32@96`, `ever_seq_acc`, `peak_seq_acc`, and `norm_n24@96`.
  2. **`+ Capture & Halt`** (`tau_cos=0.99, tau_p=0.95, K=3` from `PREREG_capture.md`), to test whether JEPA-trained dynamics also compose cleanly with inference-time halting.

## Pre-registered Success Criteria (3 test seeds)
- **J1 (Beat `baseline` & `lenz_radial`)**: Best JEPA method beats both `baseline` and `lenz_radial` on raw `Score` by `> 1x` the larger seed std (and report whether it clears `> 2x`).
- **J2 (Raise backbone OOD ceiling)**: Best JEPA method increases `n=24` and `n=32` `ever_seq_acc` over `baseline` (`0.592 / 0.340`).
- **J3 (Latent JEPA vs. supervised `ce_extra_k` ablation)**: Compare best JEPA directly against `ce_extra_k`. If `ce_extra_k` matches or beats JEPA, report honestly that the gain comes from extra unrolling / output stabilization rather than latent-space prediction.
