# Implementation supplement for the 2048-pool recovery protocol

The 197-line frozen protocol already includes option A. The previous 512-pool
seven-arm outcomes and rescale combination results were known before this
revision. This is a new run. Do not reuse earlier cohorts or pool provenance.

Use distinct bit strings sampled without replacement with seed 2026. The first
512 are also the perturbation pool. Use the switching suffix i..n-1. Natural
drift requires a prior run of eight correct suffixes. Wrong means that the
suffix is not entirely correct for each of eight updates. Retain all eligible
states at each visited radius, trying the next radius on unused sequences only
if fewer than 200 have been found. For noise use whole-answer convergence
through steps 121..128, test sigmas in increasing order independently from that
state and take the first qualifying sigma. No persistent capture masks exist.
Project cap arms at fork and after each update. Reset to the current input
embedding. Scramble by seeded independent Haar rotations per token. Shuffle
positions per state. Check none growth by aggregate end vs start and report
any decreasing logging intervals. Damage means any error through step 128
on a previously correct prefix token.

Adjudicate each length, source radius and input separately. E1 uses median
paired gains. E6 requires natural cap56 self E1-E3. Quantiles use empirical
order statistics with right-censored failures above all observations for
time. E5 also requires median recovery >= 50%. Report seed coverage. M1
uses signed paired median differences as written, including negative values.
Report negative gaps explicitly. M2 compares raw onset medians on the same
eligible sequences including censoring. Reset supplies fresh computation.
Use per-seed ratios and report unresolved if either headline median is censored
or fewer than half the seed ratios are defined. M3 uses five-fold out-of-fold
logistic regression per absolute suffix position, grouping by original bit
string. Compare against reset states at confirmation, on matched sequences.
Hold identical current input strings together as well. Report coverage and AUC.
No M3 verdict alone. No automatic error detection is tested.
