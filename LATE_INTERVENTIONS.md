# Late evidence interventions (exploratory, inference only)

Lock before running. Primary: ten randomized_time_only checkpoints, n=12, same 512
seed-2026 cases, flip one interior bit after step 128, evaluate at 172. Repeat on
the three control families. No explicit halt. Compare the existing R=160 radial
rule from step 1, through step 128 only, and after 128 only. Full-run R=80/320
are sensitivity checks. Separately scale the full injected vector after 128 by
2 or 4, or rescale each token once to its own step-32 norm before the next update.
No sign or direction reset. Apply exactly the same policy to a no-flip branch.

Report the previous unconditional stable rate (final whole sequence correct plus
last eight suffixes correct), no-flip final accuracy, and joint success on ALL
512 cases requiring old whole correct at 128, no-flip whole correct at 172
and stable switch. Also compare policies on common initially correct examples.
Primary recovery benchmark: >=50% stable switches without >5 pp mean no-flip loss
and improvement in joint success. Report seed variation, not just best radius.
