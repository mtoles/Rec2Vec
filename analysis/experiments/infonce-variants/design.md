# InfoNCE v4–v10 experiments

## Why revisit v3

The existing v3 changes the target distribution. For a measured negative it gives
positive mass to both the true positive and the partially matching negative. If
`a = s·d/V`, the negative target probability is `r = sigmoid(−a)` and the positive
probability is `1−r`. With predicted probabilities P, its negative-logit gradient
is `P− − r`. A negative with predicted mass below r is pulled upward. The positive
also gets a weaker target than the one-hot objective.

That tradeoff can help represent partial matches, but retrieval still requires the
complete match to rank first. It is a hypothesis about the observed results, not
proof that soft targets are the cause. Text validation actually improves from
0.88441 to 0.88973 at selected V=10; image validation falls from 0.53780 to 0.53313
at selected V=40. These are the seed-42 GOLD comparisons in the completed paired
experiments, not newly selected test-set results.

V also changes whether much grading survives. At s=20 and V=10, r is about 0.119
for one violation, 0.000045 for five, and 0.000000002 for ten. V3 can become almost
one-hot on much of the distance range. At V=40, a one-violation negative gets
about 0.378 of the target mass, which can be a substantial attraction.

V3 decomposes exactly into a term that raises the probability of the *pair* and
a conditional pair cross-entropy:

`L3 = −log(P+ + P−) + BCE(g, sigmoid(a))`, where `g = z+ − z−`.

V6 replaces the pair's global attraction with global attraction to the true
positive. V10 additionally stops calibrating a pair once its required gap is met.
These are two direct tests of the suspected failure mechanism.

## Notation and objectives

Every query sees the same 2B candidate layout as the existing losses: all B
positives, then all B negatives. `S` is cosine similarity; `z = s·S`, s=20.
`z+` and `z−` denote the query's own positive and own negative. `m` is the existing
transformed/clipped distance label d/V, `a=s·m`, and `g=z+−z−`.

`NCE(z) = logsumexp(z) − z+`.
`NCE_without_own_negative` removes only the measured own negative from that
normalization. Cross-row documents keep their existing role as ungraded negatives.

Each formula below is averaged over query rows. Extra graded terms apply only
to measured rows. Random/easy rows retain ordinary one-hot NCE for v4, v5, v6,
v7, v8, and v10. V9 uses binary DCL on random rows.

| CLI style | Measured-row objective | Main question |
|---|---|---|
| `infonce-ours-v4` | NCE with `z− ← z− + log(1−exp(−a))` | Can we reduce near-miss repulsion without ever attracting the negative? |
| `infonce-ours-v5` | NCE with `z− ← z− + a` | Does requiring a distance-dependent separation improve ranking? |
| `infonce-ours-v6` | `NCE_without_own_negative + K(g,a)` | Does separate pair calibration preserve the positive's retrieval pressure? |
| `infonce-ours-v7` | `NCE + 0.5·softplus(a−g)` | Does an independently weighted pair-ranking term prevent the pair from being overwhelmed by batch competition? |
| `infonce-ours-v8` | `NCE + exp(−a)·[logsumexp(z excluding own positive)−z−]` | Does a partial match belong above unrelated documents, without replacing the positive target? |
| `infonce-ours-v9` | `logsumexp(z excluding own positive, z− shifted by a)−z+` | Does removing positive-dependent gradient attenuation help graded margins? |
| `infonce-ours-v10` | `NCE_without_own_negative + K(min(g,a),a)` | Is a minimum calibrated gap better than pulling an already well-separated pair back together? |

`K(g,a)` is the Bernoulli KL divergence between target positive probability
sigmoid(a) and predicted positive probability sigmoid(g). Its stable form is:

`K(g,a) = softplus(−g) − softplus(−a) + sigmoid(−a)·(g−a)`.

Its gap derivative is `sigmoid(−a) − sigmoid(−g)`. This form avoids computing
`1−sigmoid(a)`, which rounds to zero in float32 for large a. V6's pair term has
its minimum at g=a and penalizes over-separation. V10 has zero pair loss and
zero pair gradient for every g≥a.

V4, v5, v7, v9 and v10 never attract the own negative *through its score for that
query*. Shared encoders still couple scores across queries. V5 and v7 encourage
separation beyond the requested margin; they do not stop exactly at m. V5 changes
only the measured own-negative logit, unlike the retired implementation that also
shifted every cross-row logit by the easy-negative margin.

V8 introduces an additional ordering assumption: a partially matching measured
negative is better than unrelated batch documents. Their query-specific distances
are unknown, so this is a deliberate hypothesis rather than an established label.
Its extra term vanishes at B=1. V9 at B=1 is a linear score-gap objective; its
margin contributes only a constant, so grading changes gradients only when
multiple negative candidates compete. DCL losses may be negative; that is expected.

## Controls and numerical details

All experimental objectives, including controls, compute cosine similarities and
loss arithmetic in float32 with autocast disabled for the similarity matrix.
Encoder training still uses the existing bf16 configuration.

- `infonce-fp32`: one-hot NCE with the same arithmetic as the new variants.
- `infonce-v3-fp32`: v3's target rule with the same arithmetic and explicit source mask.
- `infonce-dcl`: binary DCL; isolates the grading contribution in v9.
- Existing three-seed GOLD one-hot and v3 validation results are retained as references.

The experimental label has two entries: distance and a measured-negative flag.
It is packed from `negative_example_source` before the trainer removes metadata.
This prevents a clipped hard distance from being mistaken for an easy row when
both happen to have the same numeric label. Baseline and retrieval-mined rows
without measured distances are rejected. Existing v3 and the paper's other losses
keep their existing behavior.

At m=0, v4 masks the measured negative exactly (log weight is −∞). The positive
remains in the denominator, so the loss and score gradients stay finite. At large
m it approaches ordinary NCE. V5 with m=0 equals ordinary NCE; v9 with m=0 equals
the binary DCL control. Singleton batches and easy-only batches are tested.

## Experiment protocol

Run: `python -B -m utils.retrain_infonce_variants --run`.
Without `--run`, the command writes and prints the plan only.

The experiment uses the completed paired GOLD text and image datasets, with the
same encoders, batches, learning rate, one epoch, and duplicate-avoiding sampling
as the paper runs. It has a separate model/log root and does not replace the active
paper profile or modify the paper's condition list.

1. Seed 42: v4–v10 and the float32 v3 control each sweep V ∈ {10,20,40,80}, on both
   modalities. The float32 one-hot and binary DCL controls have no V sweep.
   This is 68 new models.
2. Select V separately per loss and modality using validation recall@5 for text
   and recall@20 for images, with the existing deterministic tie rule.
3. Repeat every selected setting and both ungraded controls at seeds 43 and 44:
   40 additional models, 108 total. Seed 42 checkpoints are reused.
4. Export validation results and three-seed means/stds, including differences from
   both the existing and arithmetic-matched one-hot controls.

All planned rows use validation only. This search does not evaluate the held-out
test split or change Fig. 3. The three-seed aggregate includes the selection seed;
it is an exploratory comparison, not an unbiased estimate after hyperparameter
search. Gains must survive seed variation before a final held-out evaluation.

The runner freezes code, source dataset files, and reference metadata. Repeating
an unchanged run ID resumes completed checkpoints; changing code/data/config
requires a fresh run ID.

## Related primary sources

The precise graded formulas above are local experimental choices, not claimed
implementations or results from these papers.

- [Decoupled Contrastive Learning](https://arxiv.org/abs/2110.06848) motivates the
  removal of positive terms from the denominator in v9 and its binary control.
- [Ranking Info Noise Contrastive Estimation](https://arxiv.org/abs/2201.11736)
  motivates testing ranked similarity levels, as in v8.
- [Rank-N-Contrast](https://arxiv.org/abs/2210.01189) provides another precedent for
  incorporating label order into contrastive learning. We do not infer distances
  for the unknown cross-row query–document pairs from other queries' labels.
