"""Linear-probe recoverability of the synthesis pipeline's own attributes.

The paper's linear-probing section claims that driving the graded objective down forces every
queried attribute to be linearly recoverable from the document embeddings. This measures that
directly, on the attributes the queries are actually built from rather than on a proxy: for one
attribute string, fit a logistic probe on frozen embeddings to predict whether a product has
that attribute, and report 5-fold CV AUC.

Labels come from the two differentiating buckets `selected_pos_features` and
`selected_neg_features`, pooled: both say "this product has this attribute", and the bucket
records only which side of the row the attribute came from, which a document embedding carries
no trace of. Each labels both products of a row at once and in opposite directions, so every
row contributes one example of each class:

    A in selected_pos_features(row)  ->  row's positive has A,      row's hard negative does not
    A in selected_neg_features(row)  ->  row's positive does not,   row's hard negative has A

`selected_common_features` and `selected_neither_features` occurrences of the same string are
left out; they are not differentiating, and mixing them in would change what the number means.
A document labeled both ways across rows (the extractor is not perfectly consistent) is kept
at its majority label and dropped on a tie. Documents recur across rows, and one is a hard
negative in more rows than it is a positive, so after that dedup the classes are near but not
at even. AUC is used rather than accuracy so the remaining imbalance does not move the number.

Which documents: text probes use only test-split products, which no checkpoint trained on;
image probes use all products, because the image split is by query and 91% of its test
products also occur in training (held_out_products explains both). The image document is the
photo, grouped by product in the CV folds; the text document is the product.

Models are every point of the main results figure, both modalities and all three seeds, read
from the manifest analysis/dump_probe_models.py writes, plus each modality's pretrained encoder
as the row the fine-tuned cells moved away from. Features are standardized inside each fold
so the L2 penalty means the same thing for a unit-norm text checkpoint and an unnormalized
CLIP one.

    python analysis/probe_attributes.py --stats_only     # attribute and document counts
    python analysis/probe_attributes.py                  # full run, writes the pdf

Outputs, all under --outdir (default tmp/):
    probe_attributes.csv   one row per (modality, attribute, model)
    probe_attributes.tex   the LaTeX table
    probe_attributes.pdf   that table, compiled standalone
"""

import argparse
import collections
import json
import logging
import multiprocessing
import os
import subprocess
import time

import joblib
import numpy as np
import pandas as pd
import threadpoolctl
import torch
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MANIFEST = "analysis/probe_models.json"
FAMILY_ORDER = ["infonce", "siglip", "mse", "cosent"]
GROUP_ORDER = ["random", "nv-mined", "ours-ungraded", "ours-graded", "ours-mixed"]

# id_key is the document unit the probe scores, group_key the unit that must not straddle a CV
# fold. For text they coincide. For images they do not: DeepFashion has up to five photos of one
# product, the extractor judged each row's attributes on the specific photo shown, and "back
# view" is a property of the photo, not the product -- so the document is the image, and the
# product is the group that keeps two views of one garment out of opposite folds.
MODALITIES = {
    "text": {
        "raw": "dataset/feature-distance-dataset_gemini-2.5-flash_1000000_fixed_distance.jsonl",
        "processed": "dataset/processed/feature-distance-dataset_gemini-2.5-flash_1000000_nolek"
                     "_rephrased-in-context",
        "pretrained": "sentence-transformers/all-mpnet-base-v2",
        "id_key": "product_id",
        "group_key": "product_id",
        "doc_key": "product_text",
    },
    "multimodal": {
        "raw": "dataset/deepfashion-inshop-image-triplets_hf_20000.jsonl",
        "processed": None,
        "pretrained": "sentence-transformers/clip-ViT-B-32",
        "id_key": "image_id",
        "group_key": "product_id",
        "doc_key": "image_path",
    },
}

TEX_FAMILY = {"infonce": "InfoNCE", "siglip": "SigLIP", "mse": "Margin-MSE", "cosent": "CoSENT"}
TEX_GROUP = {"random": "random negatives", "nv-mined": "NV-mined negatives",
             "ours-ungraded": "ours, ungraded", "ours-graded": "ours, graded",
             "ours-mixed": "ours + NV-mined, graded"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def load_models(manifest_path, modality, pretrained):
    """{label: checkpoint dir} for one modality: every figure point's seeds, plus pretrained."""
    with open(manifest_path) as handle:
        manifest = json.load(handle)
    models = {"pretrained": pretrained}
    for family in FAMILY_ORDER:
        for group in GROUP_ORDER:
            for run in sorted(manifest[f"{family}-{group}-{modality}"]):
                seed = "42" if "__seed-" not in run else run.split("__seed-")[1][:2]
                models[f"{family}-{group}-s{seed}"] = os.path.join(run, "final")
    return models


def held_out_products(modality):
    """Products no checkpoint of this modality was trained on, or None when there are none.

    Text: the processed dataset carries the leakage-free split of utils/leakage_split.py, which
    is product-disjoint. Checked 2026-09-16 across the four variants the figure's groups train on
    (base, random, NV-mined m0.1_s10, mixed m0.025_s10): the siblings rewrite only train rows,
    their train product sets are identical to the base's (123,424), and no test product appears
    in any train row. So a test product is unseen by every checkpoint, of every group and seed.

    Image: the split is train.py's seeded query split (seed 42 for every run; paper.sh never
    passes --split-seed), which partitions queries, not products. 3,099 of the 3,417 test
    products also occur in train rows, leaving 318 products, 173 probe images, at most 40 per
    attribute -- too few to probe. Image probes therefore run on all products, and the table
    says so; the graded-vs-ungraded contrast is unaffected, since every group saw the same
    positives, but absolute image AUCs and the gap to the pretrained encoder include documents
    the checkpoints trained on.
    """
    if MODALITIES[modality]["processed"] is None:
        return None
    from datasets import load_from_disk
    dataset = load_from_disk(MODALITIES[modality]["processed"])
    held = set()
    for positive, negative, split in zip(dataset["positive_id"], dataset["negative_id"],
                                         dataset["split"]):
        if split == "test":
            held.update((positive, negative))
    return held


def attribute_labels(raw_path, id_key, group_key, doc_key, min_per_class, top_attributes,
                     keep_groups):
    """{attribute: {doc: label}}, {doc: document}, {doc: group}, over both differentiating buckets.

    The two buckets are pooled rather than reported apart. Both yield the same kind of fact,
    "this product has this attribute"; the bucket records only which side of the row the
    attribute was drawn from, and the probe reads a document embedding, which carries no trace
    of whether some query required the attribute or excluded it. Splitting them would partition
    the products for no reason and skew each half's class balance in opposite directions.

    keep_groups, when given, restricts every step -- votes, the per-class floor and the ranking
    that picks the top attributes -- to documents whose group is in it, so the attributes chosen
    are the ones with enough held-out evidence rather than enough evidence overall.
    """
    votes = collections.defaultdict(lambda: collections.defaultdict(list))
    documents, groups = {}, {}
    with open(raw_path) as handle:
        for line in handle:
            row = json.loads(line)
            pos, neg = row["positive_product"], row["hard_neg_product"]
            # The buckets are disjoint, so no attribute is labeled both ways by one row.
            for bucket_key, positive_has in (("selected_pos_features", True),
                                             ("selected_neg_features", False)):
                attributes = {a.strip().lower() for a in row[bucket_key] if a.strip()}
                for product, has in ((pos, positive_has), (neg, not positive_has)):
                    if keep_groups is not None and product[group_key] not in keep_groups:
                        continue
                    doc_id = product[id_key]
                    documents[doc_id] = product[doc_key]
                    groups[doc_id] = product[group_key]
                    for attribute in attributes:
                        votes[attribute][doc_id].append(has)

    labels = {}
    for attribute, per_doc in votes.items():
        resolved = {}
        for doc_id, seen in per_doc.items():
            trues = sum(seen)
            if trues * 2 == len(seen):        # a tie is no label at all
                continue
            resolved[doc_id] = int(trues * 2 > len(seen))
        n_true = sum(resolved.values())
        if min(n_true, len(resolved) - n_true) >= min_per_class:
            labels[attribute] = resolved

    ranked = sorted(labels, key=lambda a: -len(labels[a]))[:top_attributes]
    labels = {a: labels[a] for a in ranked}
    needed = {d for per_doc in labels.values() for d in per_doc}
    return labels, {d: documents[d] for d in needed}, {d: groups[d] for d in needed}


def probe_auc(features, labels, groups, folds):
    """CV AUC of a linear probe on the frozen embedding.

    Features are standardized inside each fold before the L2-penalized fit. The text
    checkpoints end in a Normalize module but the CLIP ones do not, and fine-tuning moves the
    embedding norm, so without this a fixed C would be a different regularization strength for
    every checkpoint and the comparison between them would not be like for like.

    Folds are stratified, shuffled, and grouped so no group (an image's product) is split
    across a fold's train and test halves. The folds run serially; the parallelism is one
    level up, across attributes, so that a worker holding one GPU keeps a fixed number of
    cores rather than folds x attributes.
    """
    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0)
    scores = cross_val_score(probe, features, labels, groups=groups, cv=splitter,
                             scoring="roc_auc", n_jobs=1)
    return float(scores.mean())


def encode(path, payload, batch_size, device):
    """Embed the prepared payload with one checkpoint, in its order."""
    model = SentenceTransformer(path, device=device)
    vectors = model.encode(payload, batch_size=batch_size, convert_to_numpy=True,
                           show_progress_bar=False)
    del model
    torch.cuda.empty_cache()
    return vectors


# Set once per worker process: its GPU, its decoded payload, and the labels every checkpoint
# scores against. Held as module state because a Pool initializer is the only place to build
# them once per process rather than once per checkpoint.
_WORKER = {}


def _init_worker(gpu_queue, modality, documents, labels, groups, index, threads):
    """Claim a GPU and build this worker's payload, once.

    torch and the BLAS sklearn calls both read OMP_NUM_THREADS when they are imported, which
    in a spawned worker has already happened by the time this runs, so setting the environment
    variable here does nothing and both caps have to go through a runtime API. Left uncapped,
    each of the eight workers sizes its pools to all 208 cores: measured 2026-09-16 at about
    600 s per image checkpoint against 10 s for a single process, and 390 threads per worker
    once the probes started.
    """
    torch.set_num_threads(threads)
    _WORKER["blas"] = threadpoolctl.threadpool_limits(limits=threads)
    gpu = gpu_queue.get()
    torch.cuda.set_device(gpu)
    _WORKER["device"] = f"cuda:{gpu}"
    _WORKER["modality"] = modality
    _WORKER["labels"] = labels
    _WORKER["groups"] = groups
    _WORKER["index"] = index
    if modality == "text":
        _WORKER["payload"] = documents
    else:
        from PIL import Image
        _WORKER["payload"] = [Image.open(p).convert("RGB") for p in documents]
    logger.info(f"worker on {_WORKER['device']}: {len(_WORKER['payload'])} documents ready")


def _probe_checkpoint(task):
    """Embed every document with one checkpoint, then probe every attribute."""
    name, path, batch_size, folds, probe_jobs = task
    started = time.monotonic()
    vectors = encode(path, _WORKER["payload"], batch_size, _WORKER["device"])
    embedded = time.monotonic()
    index, modality = _WORKER["index"], _WORKER["modality"]

    jobs, meta = [], []
    for attribute, resolved in _WORKER["labels"].items():
        docs = sorted(resolved)
        features = vectors[[index[d] for d in docs]]
        target = np.array([resolved[d] for d in docs])
        groups = np.array([_WORKER["groups"][d] for d in docs])
        jobs.append(joblib.delayed(probe_auc)(features, target, groups, folds))
        meta.append((attribute, len(docs), int(target.sum())))

    # A Pool worker is daemonic and cannot spawn children, so joblib's process backend would
    # fall back to running these one at a time. Threads do run concurrently here: the fits are
    # in BLAS, which drops the GIL, and each is pinned to one BLAS thread so that
    # probe_jobs fits use probe_jobs cores rather than probe_jobs x threads.
    with threadpoolctl.threadpool_limits(limits=1):
        aucs = joblib.Parallel(n_jobs=probe_jobs, prefer="threads")(jobs)
    rows = [{"modality": modality, "attribute": attribute, "model": name,
             "n": n, "n_positive": n_positive, "probe_auc": auc}
            for (attribute, n, n_positive), auc in zip(meta, aucs)]
    del vectors
    logger.info(f"{modality}: {name} done on {_WORKER['device']} ({len(rows)} probes, "
                f"embed {embedded - started:.0f}s, probe {time.monotonic() - embedded:.0f}s)")
    return rows


def run_modality(modality, args):
    """One row per (attribute, model) for this modality."""
    spec = MODALITIES[modality]
    models = load_models(args.manifest, modality, spec["pretrained"])
    logger.info(f"{modality}: {len(models)} checkpoints")

    keep = held_out_products(modality)
    logger.info(f"{modality}: probing " + (
        f"held-out products only ({len(keep)} test-split products no checkpoint trained on)"
        if keep is not None else
        "ALL products -- the query split is not product-disjoint, so checkpoints trained on "
        "most of them"))
    labels, doc_text, doc_group = attribute_labels(
        spec["raw"], spec["id_key"], spec["group_key"], spec["doc_key"],
        args.min_per_class, args.top_attributes, keep)
    sizes = [len(v) for v in labels.values()]
    logger.info(f"{modality}: {len(labels)} attributes, {sum(sizes)} labeled "
                f"(attribute, document) pairs, {len(doc_text)} documents in "
                f"{len(set(doc_group.values()))} groups, "
                f"labels per attribute min {min(sizes)} max {max(sizes)}")
    for attribute, resolved in labels.items():
        logger.info(f"    {attribute!r}: {len(resolved)} documents, "
                    f"{sum(resolved.values())} with the attribute, "
                    f"{len({doc_group[d] for d in resolved})} groups")
    if args.stats_only:
        return pd.DataFrame()

    all_docs = sorted(doc_text)
    logger.info(f"{modality}: {len(all_docs)} unique documents per checkpoint")
    index = {d: i for i, d in enumerate(all_docs)}
    # Text ships the strings themselves; image ships paths, and each worker decodes its own
    # copy, which is faster in parallel than pickling decoded images to eight processes.
    documents = [doc_text[d] for d in all_docs]

    # The checkpoints are independent and each one is a GPU job followed by a CPU job, so one
    # worker per GPU keeps every GPU busy and overlaps one worker's probes with another's
    # embedding. A worker decodes its payload once, in the initializer, not once per checkpoint.
    context = multiprocessing.get_context("spawn")
    gpu_queue = context.Manager().Queue()
    for gpu in args.gpus:
        gpu_queue.put(gpu)
    tasks = [(name, path, args.batch_size, args.folds, args.probe_jobs)
             for name, path in models.items()]
    logger.info(f"{modality}: {len(tasks)} checkpoints over GPUs {args.gpus}, "
                f"{args.probe_jobs} probe jobs each")
    with context.Pool(processes=len(args.gpus), initializer=_init_worker,
                      initargs=(gpu_queue, modality, documents, labels, doc_group, index,
                                args.threads)) as pool:
        batches = pool.map(_probe_checkpoint, tasks, chunksize=1)
    return pd.DataFrame([row for batch in batches for row in batch])


def cell(frame, modality, family, group):
    """Mean AUC over attributes and seeds, with the seed range, as a LaTeX cell."""
    subset = frame[(frame.modality == modality)
                   & frame.model.str.startswith(f"{family}-{group}-s")]
    if subset.empty:
        return r"\textcolor{red}{pending}"
    per_seed = subset.groupby("model").probe_auc.mean()
    lo, hi = per_seed.min(), per_seed.max()
    return (f"{per_seed.mean():.3f}\\,{{\\tiny[{lo:.3f}--{hi:.3f}]}}")


def write_table(frame, outdir):
    """The LaTeX tabular plus a standalone document, compiled to pdf."""
    columns = list(MODALITIES)
    header = " & ".join(["Loss", "Group"] + [
        "Text" if m == "text" else "Image" for m in columns])
    lines = [r"\begin{tabular}{ll" + "r" * len(columns) + "}", r"    \toprule",
             f"    {header} \\\\", r"    \midrule"]

    pretrained = ["Pretrained", "no fine-tuning"]
    for modality in columns:
        subset = frame[(frame.modality == modality) & (frame.model == "pretrained")]
        pretrained.append(f"{subset.probe_auc.mean():.3f}" if not subset.empty
                          else r"\textcolor{red}{pending}")
    lines += [f"    {' & '.join(pretrained)} \\\\", r"    \midrule"]

    for family in FAMILY_ORDER:
        for i, group in enumerate(GROUP_ORDER):
            label = TEX_FAMILY[family] if i == 0 else ""
            cells = [cell(frame, m, family, group) for m in columns]
            lines.append(f"    {label} & {TEX_GROUP[group]} & {' & '.join(cells)} \\\\")
        lines.append(r"    \midrule" if family != FAMILY_ORDER[-1] else r"    \bottomrule")
    lines.append(r"\end{tabular}")
    tabular = "\n".join(lines)

    tex = os.path.join(outdir, "probe_attributes.tex")
    with open(tex, "w") as handle:
        handle.write(tabular + "\n")
    logger.info(f"wrote {tex}")

    n_attr = frame.groupby("modality").attribute.nunique().to_dict()
    caption = (
        "Linear-probe AUC for the attributes the queries are built from. One probe per "
        "attribute string: features standardized, then L2 logistic regression on frozen "
        "document embeddings, 5-fold stratified CV, predicting whether a document has that "
        "attribute. Labels come only from \\texttt{selected\\_pos\\_features} and "
        "\\texttt{selected\\_neg\\_features}, which label a row's positive and hard negative "
        "in opposite directions; a document labeled both ways across rows takes its majority "
        "label. Text probes use only test-split products, which no checkpoint of any group or "
        "seed trained on (the split is product-disjoint). Image probes use all products: the "
        "image split partitions queries, not products, and 91\\% of test products also occur "
        "in training rows. The image document is the photo, not the product, and folds are "
        "grouped by product so two views of one garment never sit on opposite sides of a "
        "fold. Cells are the mean over attributes and over three training seeds, with the "
        "range across seed means in brackets. Attributes per column: "
        + ", ".join(f"{'text' if m == 'text' else 'image'} {n}"
                    for m, n in n_attr.items()) + ".")
    document = "\n".join([
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=0.75in,landscape]{geometry}",
        r"\usepackage{booktabs}", r"\usepackage{xcolor}",
        r"\pagestyle{empty}",
        r"\begin{document}",
        r"\section*{Attribute linear probes}",
        r"\begin{table}[h]", r"\centering", r"\scriptsize",
        tabular,
        r"\caption*{" + caption + "}",
        r"\end{table}",
        r"\end{document}",
    ])
    standalone = os.path.join(outdir, "probe_attributes_doc.tex")
    with open(standalone, "w") as handle:
        handle.write(document + "\n")
    result = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
         "-jobname", "probe_attributes", "probe_attributes_doc.tex"],
        cwd=outdir, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-3000:])
        raise SystemExit("pdflatex failed")
    logger.info(f"wrote {os.path.join(outdir, 'probe_attributes.pdf')}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument("--outdir", default="tmp")
    parser.add_argument("--modalities", nargs="*", default=list(MODALITIES))
    parser.add_argument("--top_attributes", type=int, default=15,
                        help="probe this many attributes, the most labeled first")
    parser.add_argument("--min_per_class", type=int, default=25,
                        help="an attribute needs this many products on each side")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--gpus", nargs="*", type=int, default=list(range(
        torch.cuda.device_count())), help="one worker per GPU listed")
    parser.add_argument("--probe_jobs", type=int, default=6,
                        help="attributes fitted at once inside one worker")
    parser.add_argument("--threads", type=int, default=0,
                        help="torch threads per worker; 0 splits the cores evenly over --gpus")
    parser.add_argument("--stats_only", action="store_true",
                        help="report the attribute and document counts and stop")
    args = parser.parse_args()

    if not args.threads:
        args.threads = max(1, (os.cpu_count() or 8) // max(1, len(args.gpus)))
    logger.info(f"{len(args.gpus)} workers x {args.threads} threads on {os.cpu_count()} cores")
    os.makedirs(args.outdir, exist_ok=True)
    frames = [run_modality(modality, args) for modality in args.modalities]
    if args.stats_only:
        return
    frame = pd.concat(frames, ignore_index=True)
    csv = os.path.join(args.outdir, "probe_attributes.csv")
    frame.to_csv(csv, index=False)
    logger.info(f"wrote {csv}")
    write_table(frame, args.outdir)

    print("\nmean AUC by (modality, group), over attributes and seeds")
    summary = frame[frame.model != "pretrained"].copy()
    summary["group"] = summary.model.str.rsplit("-s", n=1).str[0].str.split("-", n=1).str[1]
    print(summary.pivot_table(index="group", columns="modality",
                              values="probe_auc").to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
