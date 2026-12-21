# Preregistration: delayed projection and soft radial loss

Frozen before either new training arm. Exploration motivated by TRAIN_CAP_FOLLOWUP.md
and early trajectory inspection. Same ten seeds as continuous_train.py, no seed exclusion.
The prior inference-only and always-projected checkpoints are paired historical controls.
Reuse the exact time-only schedule, minibatch RNG, 3000 optimizer steps and noisy objectives.

- delayed56: no projection during optimizer steps 1..1500. During 1501..2250 blend
  each proposed hidden state with its R=56 projection at weight (step-1500)/750.
  Use full projection thereafter. Step refers to optimizer step, not inference depth.
- soft56: no training projection. Add 0.1 times the mean squared positive excess
  max(norm(h)/56 - 1,0)^2 across tokens, sequences and all recurrent updates.
  Fixed coefficient, no sweep.

All four arms use identical hard cap 56 at inference. Primary endpoint is paired
joint success at n=12, injection after step 512, 44 more updates on 512 cases.
Use the continuous_scale.py definitions, also evaluate steps 128, 256 and n=24.
Report medians, population SD, paired wins, and step 16 vs 512 no-change accuracy.
A rescue requires median joint >=50% and >=7/10 paired wins over always-projected.
Prefer a new recipe over inference-only only if it also wins >=7/10 against that
control, exceeds its median and has no greater population SD. Assess each separately.
Results are exploratory because all seeds and both controls have been inspected.
