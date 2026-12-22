# Recovery after missed switches at n=24

Frozen before collecting per-stream traces. Exploratory follow-up motivated by
known aggregate results. Replay all ten soft56 seeds, 512 streams each, capped
at 56, using the original schedule, checkpoints and uninterrupted 4096 steps.
Require exact equality of all original slot counts and endpoint summaries.
No parameter search or training.

Index events are flips with a correct pre-state and at least one whole-answer
error during +37 through +44. Separate misses correct by +44 from those still
wrong at +44. For the latter, primary recovery means eight consecutive correct
steps after +44 before the next actual flip. Holds do not change the evidence.
Report opportunity coverage, excluding windows shorter than eight steps only
from the eligible recovery denominator. Report relapse after first recovery,
median latency to confirmation, and recovery maintained to the boundary.
Among eligible unresolved misses followed by a flip, measure correctness across
+37..+44 of that next flip against its NEW target. This does not establish a
causal rescue. Show fixed 16-step opportunity results separately.
Also count streams with any index miss and repeated index misses, and decompose
first complete-stream failures into warmup, flip scoring window, hold and wait.
Use per-seed denominators and unweighted medians over defined seed rates.
Do not infer indefinite persistence or independence of repeated observations.
