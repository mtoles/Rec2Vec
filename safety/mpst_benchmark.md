# MPST conjunctive retrieval benchmark

This experiment reuses the ten methods in the MultiConIR core table: InfoNCE,
InfoNCE-GOLD, MSE, MSE-GOLD, SigLIP, SigLIP-GOLD, CoSENT, ARM, LambdaLoss2++,
and ListNet. Dataset adapters provide IDs, titles, document text and positive
attribute annotations. Query generation, distances, batching, training,
validation selection and reporting are shared through `utils/tagged_benchmark_*`.

## Dataset and queries

- MPST unassigned tags are assumed absent. They are not verified negative labels.
- Normalize synopsis text for duplicate detection, merge identical synopses, and
  union their observed positive tags. Keep the original synopsis as model input;
  include its representative title and retain every source ID in metadata.
- Exclude records exceeding GTE's 8,192-token limit before splitting. Encode all
  retained text without truncation. No tag lists are appended to document text.
- Seeded 60/20/20 document split, seed 42. Negatives come from the same split.
- One query per document: choose 1–5 positive tags and 0–5 absent tags, uniformly
  over each feasible count. Shuffle the selected conditions within each part.
  Template: “I am looking for a movie that is ... and is not ...”. Omit the final
  part when no negative conditions were selected. Reject repeated conjunctions,
  including repetitions with different condition orders, across all splits.
- Distance is the number of missing required tags plus present forbidden tags.
  All zero-distance documents are relevant, including cross-query matches.

The prepared dataset has 13,790 documents: 8,274 training, 2,758 validation and
2,758 test. The 71 tag names remain the same across splits. This is a document
generalization benchmark, not the separate held-out-attribute probing experiment.

## Batches and evaluation

- Four source queries and 32 distinct documents: four source positives and seven
  designated negatives per query. MPST has one object type; no artificial
  categories are introduced to imitate MultiConIR's two-domain grouping.
- Joint minimum-cost assignment over all 28 negative slots minimizes the sum of
  absolute differences from target distances 1–7 for each query. Exclude source
  documents and every candidate with distance zero to its assigned query.
- Randomize candidate order with a fixed seed to resolve equivalent assignments.
  Freeze the same batches for every method and training seed. Pad the final batch
  with two training queries; record this repetition.
- Store exact distances for all 128 query–document comparisons. There are 10.64%
  zero-distance matches among other queries' documents; they receive positive
  supervision rather than being mislabeled as easy negatives.
- InfoNCE uses standard supervised contrastive targets uniform over the matching
  documents. GOLD adds the existing signed alpha/V offsets to nonzero distances.
  MSE and SigLIP use the known full distance matrix for their respective targets.
  The ranking losses retain the original source-plus-seven training lists.
- Full-corpus Recall@1/5/10 counts all zero-distance documents. Also retain
  Precision@1 and the attainable recall ceilings to avoid conflating precision
  with recall when there are multiple relevant documents.
- For local NDCG@11 and ordering, freeze ten nonmatching evaluation documents per
  source, minimizing deviation from distances 1–10. Linear gain is the number
  of satisfied conditions. Equal-grade pairs impose no ordering. Monotonicity
  averages strict wins between adjacent distinct grades; complete ordering
  requires all such comparisons to be correct.

## Training and selection

GTE-base-en-v1.5 uses the existing pinned revision, one epoch, seeds 42–44,
AdamW at 2e-5, zero weight decay, cosine schedule, 10% warmup, gradient clipping
at 1, BF16 encoding and FP32 loss computation. Activation checkpointing and
encoder groups of eight reduce memory; the loss still sees the complete 4×32
matrix, with one optimizer step per complete batch. No learning-rate sweep.

The existing grids produce 101 effective settings and 303 trained models:

| Method | Settings |
|---|---:|
| InfoNCE | 1 |
| InfoNCE-GOLD | 84: six alpha values × fourteen signed V values |
| MSE | 4 distinct margins from the existing easy-distance/V grid |
| MSE-GOLD | 3 V values |
| SigLIP | 1 |
| SigLIP-GOLD | 4 V values |
| CoSENT, ARM, LambdaLoss2++, ListNet | 1 each |

GOLD-MSE's easy-distance cells are equivalent because all distances are known;
there are no unmeasured easy targets to tune. Binary MSE cells with identical
easy-distance/V ratios are also equivalent. These duplicates are not retrained.

Select hyperparameters independently for each core-table metric by the mean
validation score across all three seeds. Freeze selection before evaluating
selected checkpoints on test. Print the same row order and parenthetical GOLD
deltas as the MultiConIR table. Preserve existing experiment artifacts unchanged.

Preparation: `python -m utils.run_tagged_benchmark`

Run: `python -m utils.run_tagged_benchmark --run --per-gpu 1`

The runner saves its code snapshot and input hashes. Completed training and test
markers permit resuming and regenerating the table without repeating evaluations.
Different dataset adapters must define their predicate vocabulary and missing-label
semantics; MPST's closed-world assumption is not automatically justified for them.

## Ten-percent training experiment and queue order

The additional experiment uses a fixed seed-42 sample of 827 of the 8,274 parent
training movies, retaining their existing queries and labels. All training
negatives are rebuilt from those 827 movies using the parent's frozen batch
implementation. One epoch has 207 optimizer steps; the same 10% warmup fraction
gives 21 warmup steps. Model initialization remains the original pretrained GTE
checkpoint. The validation/test JSONL files and evaluation families are copied
byte-for-byte from the full-data experiment: 2,758 movies in each split.

Both experiments retain all 101 settings and seeds 42–44, hence 303 models each.
Hyperparameters are selected independently on validation within each experiment;
results and checkpoints use separate directories.

Current priority and recovery order:

1. Finish the full-data models already active when priority was corrected. No new
   full-data jobs are launched while these processes drain.
2. Complete the 303-model ten-percent sweep, selected test evaluations and table,
   using four workers per GPU (32 concurrent models).
3. Recover validation for saved full-data encoders without retraining them, then
   finish the remaining full-data configurations with three workers per GPU.

The original controller resumed full-data work after eight first-wave validations
ran out of GPU memory. That controller is superseded by
`utils/prioritize_tagged_subset.py`. It keeps full-data work waiting if the smaller
sweep fails; an explicitly recorded memory retry can lower concurrency to three.
The original coordinator is retired only after its active children have exited.

Evaluation now uses batches of eight instead of 64; training remains four queries
and 32 documents, encoded in groups of eight. The new memory check includes real
optimizer states and the three heaviest smaller-dataset batches: maximum reserved
training memory was 14.56 GiB and evaluation memory was 4.87 GiB. The concurrency
policy reserves 8 GiB per GPU plus 1.5 GiB per worker above measured reserved memory.

Existing full-data validation artifacts are archived before recomputation so all
reported validation and test scores use the same inference batching. Saved encoder
weights are fingerprinted before and after recovery. For older failed jobs that
lack initial-forward records, replayed diagnostics are labeled as replays and
checked against an observed matched-seed initial forward. They are not presented
as recovered measurements from the failed process.

Active queue: `/home/mtoles_google_com/Rec2Vec/logs/retrain/mpst-priority-recovery-20261226`.
Historical failed queue: `/home/mtoles_google_com/Rec2Vec/logs/retrain/mpst-10pct-priority-20261225`.
Smaller dataset: `/home/mtoles_google_com/Rec2Vec/dataset/processed/mpst-conjunctive-train10pct-v1`.
Smaller sweep: `/home/mtoles_google_com/Rec2Vec/logs/retrain/mpst-10pct-core-20261225`.
