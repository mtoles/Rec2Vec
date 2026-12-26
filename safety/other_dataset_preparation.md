# Additional annotated-document benchmarks

Active datasets: **MPST and WDC-PAVE**. CUAD and all UDA-Bench datasets were dropped at user request on 2026-12-25. The preparation notes below remain as an archive; they do not authorize training on dropped datasets.

CUAD and CSPaper prepared artifacts and the CUAD sweep plan are archived under the nearby `old/` directories. No CUAD or UDA training was started.

CUAD, WDC-PAVE and UDA-CSPaper use the MPST query, exact-distance assignment,
multi-positive training, evaluation and per-metric validation-selection protocol.
This preparation does not start additional model training.

## Labels and document inputs

CUAD uses its 33 explicit Yes/No clause-presence annotations. Join the full-text
JSON release to the annotation CSV by case- and punctuation-normalized filenames,
requiring an unambiguous match. Model input is the original full contract context,
not the annotated answer spans or a generated description. Exclude contracts with
no positive labels because the current recipe requires at least one positive
condition. Exclude exact-text duplicate groups with contradictory binary labels.

WDC-PAVE uses its all-attributes normalized release, taking train_large and test
once each before resplitting. Every annotated field/value is a separate binary
predicate, such as `color = black`. Preserve multi-valued annotations: black and
red need not be mutually exclusive. Do not automatically invent bins, synonyms,
value implications or single-value exclusivity. Model input is the source title
and description. Product-cluster identifiers keep offers for one product in the
same split. No metadata predicate list is appended to the document text.

UDA-CSPaper uses full source PDF text extracted with `pdftotext -layout`, matched
to the supplied PDF filenames. Source collection uses the published public Drive
file IDs where available and exact versioned arXiv IDs otherwise. Papers without
an accessible identified source remain explicitly excluded. Never replace a
paper's text with its annotation row, abstract or generated summary. Exclude the
paper title and filename from query predicates. Split multi-valued cells on the
release's `||` separator. Different versions of one arXiv paper share a split.

For WDC-PAVE and UDA-CSPaper, an unannotated field/value is assumed absent, as
approved for MPST. This is a labeling assumption, not verified absence. Explicit
`No` values are retained as field/value predicates, not discarded as missing.

Field/value vocabularies are derived separately within each split for query
generation. Test-only values cannot enter training query text through the
negative-condition sampler. The union vocabulary is used only to index the exact
distance matrices and to store the dataset schema.

## Shared preparation

- Remove duplicate source text before splitting and keep source-entity groups
  together. Split near 60/20/20 at group boundaries with seed 42.
- Exclude documents above the same pinned GTE tokenizer's 8,192-token limit.
  Retained documents are encoded in full, without truncation.
- Generate 1–5 positive and 0–5 negative conditions; reject repeated conjunctions.
- Use four-query, 32-document batches and joint minimum total deviation from
  designated negative distances 1–7, with exact distances for all 128 pairs.
- Freeze source-plus-ten evaluation lists targeting distances 1–10. Keep the same
  multi-relevant recall and tied-grade ordering definitions as MPST.
- If the retained splits cannot provide 32 training documents and eleven
  evaluation documents, save an unavailable report instead of changing context
  handling, fabricating examples or launching an incompatible experiment.
- Produce the batch-distance histograms, first-batch HTML, source hashes, and
  dataset reports. Ready datasets get the same 101-setting, three-seed sweep plan;
  equivalent hyperparameter cells are not retrained.

Implementation: `utils/other_tagged_datasets.py` and
`utils/prepare_tagged_dataset.py`. Source-PDF collection:
`utils/fetch_cspaper_documents.py`. MPST's running experiment uses its frozen
code snapshot; these preparation changes do not alter that run.
