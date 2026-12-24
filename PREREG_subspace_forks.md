# Matched decision-subspace interventions
Frozen before these four-arm comparisons. Prior recovery and combo results known.
Reuse the verified 2048-study forks, model hashes, new-target exclusions, suffix,
256-step horizon and scoring. Natural cap56 self at n=12 primary, n=24 secondary.
Separate cap80 provenance, noise and permanent new inputs. No training.
Compare h/8, h-7Ph/8, Ph+(h-Ph)/8 and current anchor x, once at fork, then
cap56 immediately and after every update. P projects per token onto the two
orthonormal SVD rows of head.weight as in run_jepa_combo. Here apply that basis
to raw h before LayerNorm. This is a coordinate intervention, not an exact
logit-preserving decomposition. Report size of the intervention as well.

Primary outcome is durable recovery with every initially correct prefix token
preserved throughout steps 1..128 (require at least one such token, report coverage).
Durable means eight correct suffix steps confirmed by 128 and no eight-step
relapse within the following 128. Report recovery, conditional relapse, durable,
prefix token survival over steps 1..128, immediate post-intervention retention,
step 128 retention and whole safe-prefix survival. These measure readout, not
latent information. Report per-seed values, medians and quartiles, paired wins
and losses. No significance claims or pooling. Verify archived reset controls
on overlapping states. Zero-count seeds are reported without imputation.
