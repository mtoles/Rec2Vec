# Compact InfoNCE objectives: v11–v18

The second sweep tests eight compact ways to use a measured constraint distance.
These are local experimental objectives; improvement and novelty are not assumed.

## One common notation

For one query, z is the vector of s·cosine logits (s=20), g=z₊−z₋,
m=clip(d/V,0,1), and a=s·m. The own positive and measured negative are + and −.
Let U=Σⱼ exp(zⱼ−z₊), summing only over the other rows' documents. Then

- N = log(1 + U + exp(−g)) is ordinary InfoNCE.
- C = log(1 + U) is InfoNCE excluding the measured negative.
- P is softmax(z), and [x]₊ = max(x,0).

All formulas below apply to measured rows and are averaged across queries.
Random/easy rows use ordinary InfoNCE. No distances are invented for other rows'
documents. All losses and similarity matrices use float32; encoders retain bf16.

| Version | Equation | Hypothesis |
|---|---|---|
| v11 | ℒ = log(1 + U + a/(1+a) · exp(−g)) | A rational confidence weight preserves distance variation longer than v4's exponential weight. |
| v12 | ℒ = log(1 + U + (1+a) · exp(−g)) | The logit margin log(1+a) may avoid v5's aggressive large margins. |
| v13 | ℒ = log(1 + U + exp(−g/(1+a))) | Relative rather than absolute pair gaps may use the graded signal better. |
| v14 | ℒ = C + log(1 + exp(a−g)) | Direct pair ranking may help when batch competition weakens the measured pair's gradient. |
| v15 | ℒ = −log(P₊ + P₋/(1+a)) | Partial relevance can receive credit without imposing fixed probability mass on the negative. |
| v16 | ℒ = N + g/(2+a) | A rational soft target may retain grading across a larger distance range than v3. |
| v17 | ℒ = C + √(1 + [a−g]₊²) − 1 | A one-sided margin with bounded gradient can correct unmet large margins without pulling sufficient gaps back. |
| v18 | ℒ = (1−m)C + mN | Weighting the conditional pair penalty outside the logarithm caps near-miss repulsion. |

The independent pairwise control is ℒ = C + log(1 + exp(−g)) on measured rows,
and ordinary InfoNCE on random rows. It isolates the normalization change in v14
from the benefit of distance supervision. It therefore needs the measured-source
indicator, although it ignores the distance value.

## Interpretations and limits

V11 is a mapping ablation of v4; v12 is a mapping ablation of v5. Neither is
presented as a new contrastive learning principle. V11 masks the own negative at
zero distance and approaches ordinary InfoNCE as a grows. V12 recovers ordinary
InfoNCE at a=0 and adds log(1+a) to the own-negative logit.

V13 increases the own-pair temperature to 1+a. Its modified negative logit is
z₊ + (z₋−z₊)/(1+a), including gradients through z₊. For a fixed target pair
probability, the required gap grows with 1+a, but the gradient also weakens.
It softens incorrectly ordered pairs as well as correctly ordered ones. At B=1,
large a gives a log(2) loss floor for finite gaps. This is a distinct hypothesis,
not a claim that larger distances always receive stronger training pressure.

V14 separates pair normalization from unrelated competition. At B=1 it equals
v5. In larger batches it keeps pair-ranking pressure even when unrelated
candidates dominate. It continues to encourage separation above a.

V15 has the unique optimal probability assignment P₊=1 when a>0 and probabilities
are unconstrained. Unlike v16, it does not prescribe mass on the own negative.
It can still attract that negative: its own-negative gradient has the sign of
(a−U), so unrelated competition can cause partial-positive attraction. At a=0,
the own pair is interchangeable. At B=1, severely inverted pairs approach a
log(1+a) loss plateau with vanishing correction. This limitation is part of the
hypothesis being tested.

V16 is soft-target cross-entropy with negative target mass 1/(2+a) and positive
mass (1+a)/(2+a). Its pair optimum is g=log(1+a), not a. V15 and v16 use the same
rational relative relevance 1/(1+a), through different likelihoods.

V17's own-pair derivative with respect to g is −u/√(1+u²) for u=[a−g]₊,
and zero for g≥a. Its magnitude is bounded by one in logit units. Unlike v10's
Bernoulli KL, it does not develop tiny curvature merely because a is large.
The implementation evaluates the penalty as u²/(√(1+u²)+1), avoiding subtraction
of nearly equal numbers.

V18 interpolates between two likelihoods. Equivalently it adds
m·log(1+exp(−g)/(1+U)) to C. This differs from weighting exp(−g) inside the
normalizer: the own-negative logit gradient is at most m, even if that negative
dominates the batch. At m=0 the own negative is excluded; at m=1 the loss is N.

V11, v12, v13, v14, v17, and v18 never attract the own negative through that
query's score. Shared model parameters still couple different scores. V14, v17,
and v18 are the strongest new hypotheses for testing the strength and stopping
behavior of graded pair supervision; validation determines which survive.

## Validation protocol

The new experiment is `infonce-v11-v18`, with a separate source bundle, model root,
and log root. The bundle contains the trainer integration in `clean-train.patch`.
The active v4–v10 trainer stays unchanged while its jobs run.

1. Run all eight variants at V ∈ {10,20,40,80}, plus the pairwise control, for
   both text and images with seed 42: 66 models.
2. Select V by validation recall@5 for text and recall@20 for images.
3. Repeat each selected loss/modality setting at seeds 43 and 44: 36 more models,
   102 new models total.
4. Reuse the completed v4–v10 selected validation runs, including the float32
   one-hot control, and the original paper validation references. Check exact
   query, corpus, and pair identities before comparing results.

The run waits for v4–v10 to finish before using the same eight GPUs, two jobs per
GPU. All model selection and reporting use validation. The three-seed aggregates
include the selection seed and are exploratory. Held-out test results and the
paper's active profile are not changed by this sweep.

Each bundle copies the project Python sources and configuration, then applies
`clean-train.patch` within the copy. Datasets and artifact roots are symlinked;
source files are copied, not symlinked. The runner freezes their hashes and all
reference/data hashes. Run it from the bundle with:

`./.venv/bin/python -B -m utils.retrain_clean_infonce --run --wait-for-previous`
