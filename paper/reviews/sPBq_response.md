# Response to Reviewer sPBq

### Critical Weaknesses:

> **The benefit of accurate violation counts could be isolated more clearly.**

We agree that the distinction is important. We tested finer-grained CoSENT ranks based on d and found slightly lower recall than with a fixed intermediate rank. We report the comparison below.

> **The empirical gains and their transfer to human queries require a more qualified interpretation.**

This is a fair weakness. We will update the framing to reflect the small InfoNCE gains and emphasize the human image results. Within-loss correlations remain high on average for text, but not for images.

### Questions For Authors:

> **Contribution of violation counts. Have you compared the measured violation counts with a fixed intermediate target or shuffled counts on the same GOLD training data?**

We did not run these experiments.

> **Generalization to human-written queries. How do you interpret the lower mean recall on human-written image queries for several reweighted objectives in Table 2?**

We do not have a specific explanation beyond the somewhat small Human Image sample size. 

> **Quality of synthetic supervision. Was a sample of the generated attributes and rewritten queries manually checked?**

We annotated 50 examples on each dataset and find that attributes are correct on text 97.3% and on images 98.4%. 

> **Connection to the theoretical analysis. Have you evaluated attribute recoverability in the trained embeddings using affine probes?**

Yes. After training the probes, we find that linear recoverability does not increase with GOLD relative to the baseline. We will remove the proof from the paper.

