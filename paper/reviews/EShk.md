## Official Review of Submission49591 by Reviewer EShk

Official Review by Reviewer EShk

21 Oct 2026, 17:31 (modified: 06 Nov 2026, 07:36)

Everyone Revisions

### Paper Summary:

The paper targets (product) retrieval with conjunctive queries ("has a, b, c; does not have x, y"). It primarily proposes the following ideas:

- GOLD mining: an LLM (Gemini 2.5 Flash) extracts attributes from a (positive, hard negative) pair. A query is composed from them, so the hard negative violates a known number d of the query's conditions.

- GOLD reweighting: each loss term is modified to give partial credit to hard negatives according to d. The strategy is tried with Margin-MSE, InfoNCE, SigLIP and CoSENT.

The paper uses/builds text (ESCI) and image (DeepFashion) datasets of synthetic triples + 133 (text) and 83 (image) human-written queries. Results are reported over all-mpnet-base-v2 and CLIP ViT-B/32 encoders under four losses. The proposed method is also compared against binary baselines and NV-Retriever.

**Presentation:** 3: Clear and easy to follow.

**Informativeness:** 2: I learned something interesting or useful.

**Soundness:** 1: I have significant concerns about the paper’s soundness that do not appear easy to address.

### Critical Strengths:

- Conjunctive and negated queries are a known weakness of bi-encoders, and the paper explains why binary negatives discard graded information.

- The proposed modifications applied for various loss families including Margin-MSE, InfoNCE, SigLIP and CoSENT.

- The human set tests transfer to non-LLM queries, and the win-rate diagnostic (Fig. 4) separates hard-negative from easy-negative behavior.

- The experimental details including hyper-parameters, prompts, dataset details are clearly stated.

### Critical Weaknesses:

#### Evaluation and the results:

- (i) InfoNCE is the best loss in both modalities, and for InfoNCE the gain from GOLD reweighting over the plain baseline is negligible: +0.001 on synthetic text and images. The significant improvements appear only for SigLIP, Margin-MSE and CoSENT, which are weaker starting points, and even after those gains none of them reaches the InfoNCE baseline (e.g., CoSENT text 0.866 vs. 0.890). GOLD mining alone lowers text recall for all four losses.

    The primary focus for our paper is for GOLD reweighting, which requires GOLD mining. The GOLD mining result itself should be viewed as an ablation rather than the primary result. We will adjust the framing throughout the paper to make this distinction more clear.

- (ii) Results against NV-Retriever are mixed: GOLD loses on Margin-MSE text (0.865 vs. 0.870) and CoSENT text (0.866 vs. 0.867), and the InfoNCE image comparison is not significant (p = .093).

    It is correct that in some cases the results are mixed. However, GOLD achieves the strongest result in both the Image and Text domain and consistently improves across all loss functions in the image domain. Thus we conclude that GOLD is the optimal strategy in many cases, but report full results for completeness.

- (iii) Two small backbones (all-mpnet-base-v2 for text and clip-ViT-B-32 for image) and one epoch are used.

    We surveyed all papers accepted to ICLR 2026 pertaining to encoder research. Of these, only 36% (32/89) evaluate multiple model families. Even fewer (14.6%, 13/89) studied multiple model sizes within the same family. We are unaware of a theoretical reason why some architectures would struggle more or less with this type of fine-tuning. Therefore, due to resource limitations and the large number of training runs necessary (96), we chose the most popular models in the 50M-500M parameter range.

    We train for one epoch because, with an abundance of synthetic data, training converges after one epoch for all models. Further training would likely merely overfit the models at additional cost. Regardless, we are unclear how the existence of additional hyperparameter choices would invalidate the contributions presented.

- (iv) There is no evaluation on an existing conjunctive/negation benchmark (e.g., MultiConIR, and NevIR, ExcluIR, and WANDS).

    MultiConIR is an evaluation-only dataset, so we cannot evaluate our training method on it. 

    WANDS queries are not conjunctive/negation. Nothing in the paper suggests they encouraged or enforced this property during query generation.

    NevIR and ExcluIR are derived from Wikipedia. We could not think of a realistic reason why users would seek out Wikipedia pages with extended conjunctive queries. E-commerce products and images can be reasonably well-specified by a list of included and excluded attributes, whereas an article about Avengers: Endgame (ExcluIR Figure 1) cannot be. Therefore we intentionally excluded these datasets in favor of more realistic scenarios.

    We thank the reviewer for hilighting this gap in the literature and emphasizing our contribution.


- (v) General retrieval quality after fine-tuning is not reported, so a regression is possible.

    General retrieval quality after fine-tuning is reported in Figure 1, Figure 4, and Table 2 (Appendix B)

- (vi) Zero-shot recall is also missing.

    | Untrained checkpoint | Metric | Main | Human (matched) |
    |---|---|---:|---:|
    | MPNet — text | Recall@5 | 0.6934 | 0.9023 |
    | CLIP — image | Recall@20 | 0.2467 | 0.3735 |

    Fine-tuned recall exceeds zero-shot recall in all cases; regression did not occur.

- The abstract & introduction emphasize discriminating queries whose hard negatives subtly violate conditions. Reweighting explicitly penalizes hard-negative errors less, and the authors show it lowers hard-negative win rate while raising recall. It could be framed better for clarity.

    We thank the reviewer for this point and agree. We will update the paper accordingly, throughout. Win rate and recall are indeed separate objectives and we feel that some existing work conflates these. We believe our work is among the first that explicitly addresses this tradeoff, at least in the conjunctive query domain.

- Training, test and the rephrasing all use the same LLM. Queries have about 10 conditions, which is long compared with real e-commerce queries. Please comment on biases.

    We are confused by this comment. Is the reviewer suggesting that we should use different LLMs for different stages of the dataset generation pipeline? We found that Gemini Flash produced qualitatively high quality results for all pipeline stages at reasonable cost. These tasks are not very hard for state-of-the-art generative models, so likely most large models would work. More importantly, we find that results on this particular data synthesis pipeline correlate strongly with results on human queries, validating the approach end-to-end (Figure 5).

- The theory covers Margin-MSE. However, empirically Margin-MSE is not the best loss, and the gains and the best results come from InfoNCE, SigLIP and CoSENT.

    We chose to prove the theory in Margin-MSE because we found it the most conceptually intuitive. At this time, we are not certain whether a similar result can be proved for InfoNCE and SigLIP. We are confident the result would not hold for CoSENT because it operates on ordinal rankings.

- The CoSENT variant ignores d and just assigns rank 1/2 to all hard negatives, yet it shows the largest gain (+0.044 on text). It is worth explaining.

    CoSENT relies on ordering in its loss function. By creating the rank 1/2, we increase the resolution of the training objective from two ranks to three, which we believe to be quite significant.

- Missing inference details. Please comment on whether it requires any change (query re-writing using Gemini?) to the inference pipeline?

    Query rewriting does not occur during inference, only during dataset creation (Section 3). Therefore there are no changes to the inference pipeline.

- Missing training and inference costs (time benchmarking). The proposed method concerns real-world application where inference time can be an important factor.

    The training costs are essentially identical between all models on the same task. The computational change to each loss function is imperceptably small, and the computational difference between loss functions is also negligible.

    The inference cost and speed for all models is exactly identical. Only the weights differ.

### Questions For Authors:

1. How does GOLD behave with constant partial credit, shuffled d, or a down-weighted binary loss? Do the CoSENT results (no d) show that d is not needed?

    We do not expect the CoSENT result to generalize to other models because it is the only loss function based on ordinal ranking.

2. Which test set (mined or non-mined) is each model evaluated on, and is the split by product?

    Models are evaluated on queries from the mined dataset. We will clarify this in the paper. Splits are chosen to ensure that no product nor query appears in multiple sets. 

3. What is the retrieval corpus for Recall@5/@20, and what are results restricted to hard negatives or to a corpus with many near-duplicate products?

    For Main Recall@5/@20, the retrieval corpus contains all unique positive and negative documents appearing in the test split. Human-query evaluation uses this corpus plus the human queries’ positive documents. We do not restrict to hard negatives; rather our corpus matches the original dataset test distribution of products, as one would expect in a production-like scenario.

4. Why does GOLD reweighting hurt human image recall for three of four losses, and what is the within-loss correlation between synthetic and human results?

    We do not have a specific explanation for that result except that, of the four datasets, Human Image has the lowest sample size, so the probability of a noisy result is the greatest. 

    Within-loss correlations are:

    | Scope | Text r | Text ρ | Image r | Image ρ |
    |---|---:|---:|---:|---:|
    | All losses | 0.729 | 0.721 | 0.787 | 0.653 |
    | InfoNCE | 0.306 | 0.310 | 0.354 | 0.421 |
    | SigLIP | 0.625 | 0.756 | −0.547 | −0.422 |
    | Margin-MSE | 0.911 | 0.844 | −0.176 | −0.230 |
    | CoSENT | 0.637 | 0.484 | 0.793 | 0.727 |

    

5. How accurate are the LLM-derived d labels on a human-audited sample?

6. Please consider reporting numbers on existing datasets such as MultiConIR.

MultiConIR does not include a training dataset, nor sufficient raw data to create one. We feel that collecting additional data for the domains in MultiConIR is beyond the scope of this paper.

7. Please comment on inference and latency.

Inference latency is identical for all models on each dataset.

**Flag For Ethics Review:** No

**Rating:** 1: Clear rejection

**Confidence:** 3: I am familiar with this topic and its relevant literature.

**Add:**

