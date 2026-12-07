## Official Review of Submission49591 by Reviewer sPBq

Official Review by Reviewer sPBq

29 Oct 2026, 21:44 (modified: 06 Nov 2026, 07:36)

Everyone Revisions

### Paper Summary:

This paper studies dense retrieval for conjunctive queries containing multiple required and forbidden attributes. It introduces GOLD mining, which constructs queries and hard negatives with known numbers of violated conditions, and GOLD reweighting, which incorporates partial credit into four retrieval objectives. Experiments cover text-based product retrieval and apparel image retrieval, with additional evaluation on human-written queries. The paper also provides a theoretical connection between low GOLD Margin-MSE loss and affine recoverability of attributes under explicit assumptions.

**Presentation:** 3: Clear and easy to follow.

**Informativeness:** 2: I learned something interesting or useful.

**Soundness:** 2: I have minor or fixable concerns about the paper’s soundness.

### Critical Strengths:

- A practically relevant problem and an intuitive supervision strategy. Conjunctive queries require retrieval models to distinguish between candidates that satisfy different subsets of the requested conditions. The paper makes useful distinctions among negatives explicit by constructing examples with known attribute violations. The combination of targeted data construction and partial-credit supervision is straightforward to understand and potentially useful for product retrieval.

- Evaluation across objectives and modalities, supported by theoretical analysis. The authors investigate four loss families in both text and image retrieval, compare mining alone with mining plus reweighting, and report multiple seeds and paired statistical tests. The distinction between hard-negative win rate and retrieval recall provides an informative perspective on the effects of the proposed modifications. The theoretical analysis offers an additional motivation by showing how count-based supervision can preserve affinely recoverable attribute information under stated assumptions.

### Critical Weaknesses:

- The benefit of accurate violation counts could be isolated more clearly. The comparison between GOLD mining and GOLD reweighting supports the usefulness of modifying supervision, but leaves open how much improvement requires accurate violation counts rather than a fixed amount of partial credit for hard negatives. This distinction is relevant because the CoSENT variant assigns all hard negatives the same intermediate rank. On the same GOLD training data, comparisons against fixed intermediate targets and shuffled violation counts would help establish the specific contribution of count information. I consider this a limitation of the current mechanistic evidence rather than a fundamental problem with the approach.

- The empirical gains and their transfer to human queries require a more qualified interpretation. Improvements over the strongest InfoNCE baseline on the synthetic evaluations are small and are not statistically significant in the reported comparisons. On human-written image queries, Table 2 also shows lower mean recall for the reweighted variants of InfoNCE, SigLIP, and Margin-MSE relative to their respective baselines. The small human evaluation set limits firm conclusions, but the cross-model correlation in Figure 5 does not by itself establish that the gains from a particular training modification transfer to human queries. A direct discussion of these differences, with uncertainty estimates, would clarify the scope of the results. A small manual audit of attribute extraction, violation counts, and query rewriting would also strengthen confidence in the supervision pipeline.

### Questions For Authors:

1. Contribution of violation counts. Have you compared the measured violation counts with a fixed intermediate target or shuffled counts on the same GOLD training data? Such a comparison would help distinguish the benefit of accurate counts from that of giving hard negatives partial credit more generally.

2. Generalization to human-written queries. How do you interpret the lower mean recall on human-written image queries for several reweighted objectives in Table 2? Could you provide uncertainty estimates for these differences and discuss whether particular query characteristics help explain the results?

3. Quality of synthetic supervision. Was a sample of the generated attributes and rewritten queries manually checked? It would be helpful to know how often positives satisfy all conditions, the assigned violation counts are accurate, and rewriting preserves the original constraints.

4. Connection to the theoretical analysis. Have you evaluated attribute recoverability in the trained embeddings using affine probes? This could help connect the theoretical results to the representations learned in practice.

**Flag For Ethics Review:** No

**Rating:** 3: Weak acceptance

**Confidence:** 2: I have broad familiarity with this field but little or no direct research experience on this topic.

**Add:**

