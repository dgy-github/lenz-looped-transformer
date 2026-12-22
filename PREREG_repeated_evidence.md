# Preregistration: repeated evidence updates without state reset

Status: frozen before the first rollout. See the companion SHA-256 file.
The earlier single-flip results motivated this design. This is a new test stream
with previously inspected checkpoints. No tuning, weight updates or seed exclusions.

## Models

Primary: soft56. Paired comparisons: delayed56 and randomized_time_only (inference
cap only). Use the ten existing seeds 42,123,777,1,2,3,5,8,13,21 per family.
All use the same per-token cap 56 on the accumulated state after every update.
Also run soft56 without the inference cap at n=12 as a mechanistic control.
Primary length 12, secondary 24. Verify each state dict against its manifest.
CPU float32, one torch thread per worker. No Halt, replay, teacher forcing or reset.

## Continuous protocol

For each length generate 512 independent streams with a dedicated CPU torch generator
seeded 20261221+n. Share exactly the same streams across models. Initialize h only
once from the initial input. Warm up 64 updates. Follow with 63 slots of 64 updates,
ending at absolute time 4096. The time-1024 endpoint is the first 15 slots of that
same run. No restart at 1024. Persist the new input and hidden state across slots.

Each successive group of three slots contains two flips and one unchanged-input
control, randomly permuted independently for each stream. Thus each stream receives
10 flips and 5 holds by 1024, 42 flips and 21 holds by 4096. Draw all initial bits,
then random scores of shape [21,3,512] (minimum marks hold), then offsets [63,512]
uniformly in 0..20 and positions [63,512] uniformly in 4..n-5, zero based.
After the offset updates, toggle one bit of the current input on flip trials.
Revisiting a bit is allowed. A hold uses the identical input. Score the true cumulative
prefix parity. The model sees only current input and its own state. It receives no
clock, masks, event flag, explicit norm reset, or instruction to forget.
Controls are randomized slots on the continuing path, not counterfactual branches.

## Metrics

Use every scheduled trial, including those starting wrong. Report per seed and
median across ten seeds. Record mean and population SD for context.
- Pre: whole sequence correct immediately before a slot event.
- Stable switch: whole sequence correct throughout updates +37..+44 after a flip.
- Hold: initially correct and whole sequence correct at every update +1..+44
  on a no-change slot. Report conditional retention given pre-correct separately.
- Joint flip: pre-correct AND stable switch. This differs from the prior branched
  joint metric. Report prefix damage at +44 among initially correct prefix tokens.
- Complete stream: correct throughout steps 57..64, every flip and hold passes
  its joint criterion, and no error outside the first 36 updates after each flip,
  including the waiting periods and the final step. Also report endpoint accuracy
  and fraction of streams with at least one joint failure. Continue after errors.
- Compare first 15 slots against last 15 slots (49..63) within the same trajectory.
  Report matched per-seed differences against controls. No independent-event tests.

## Decision rules

At n=12 for soft56 require (M1) median joint flip >=90% and hold >=90% at both
horizons, (M2) median paired drop in joint flip from first to last 15 slots <=5 pp
and last-window median >=90%, and (M3) median complete stream fraction >=50% at
4096. Report separately. Only passing all three supports reliable sustained
updating in this protocol. High event rates alone cannot establish uninterrupted
performance. At n=24 report the same thresholds as secondary evidence only.
M4: report soft vs delayed and inference-only joint wins at 4096, ties separately.
No inference of indefinite stability, causal mechanism or general task transfer.
