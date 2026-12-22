# Matched rescale plus continuous cap forks

Frozen before any combination rollout. Existing seven-arm outcomes are known.
Reuse all 20 saved state pools from PREREG_error_recovery.md, with the same
models, anchors and scoring. Verify pool hashes against the three saved control
arms cap56, cap40 and oracle_rescale. No training, resampling or exclusions.

Multiply h once before the first update. After each of 256 updates project each
token to the specified maximum norm. Primary pair (0.25,56). Secondary pairs
(0.25,40), (0.5,56), (0.125,56). No selection across pairs for primary claims.
Evaluate natural drift with unchanged input first at n=12 and separately n=24.
Also report perturbations and permanent new evidence separately. Report source
radius strata. This tests recovery at known error times, not detection.

Recovery requires an eight-step correct suffix run completed by step 128.
Relapse is eight successive suffix errors within 128 steps after confirmation.
Durable = recovered without relapse / all eligible states. Count failures as
censored. Report conditional onset and excess latency, prefix damage, medians
and quartiles over seeds, and paired durable differences vs all three controls.

C1 median recovery >=90%. C2 median relapse <20%. C3 median paired durable
gain >0 against both the matching cap alone and oracle_rescale. Require all
three on the same arm, condition and length for joint success, with ten defined
seed values. Report wins/ties/losses separately. No extrapolation from the
secondary arms or from new evidence to autonomous correction.
