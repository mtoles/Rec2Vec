"""PCA visualization of attribute separation: each family's graded loss vs its control.

For each category noun and each of its top-5 title adjectives, embed that
category's products with every checkpoint, project to 2d with PCA, and color
points blue if the adjective is in the title, red otherwise.

PCA is unsupervised, so separation visible here is a dominant axis of the
space rather than something fit to the labels. Because PCA can also hide a
real but low-variance direction, each panel reports a supervised linear-probe
AUC on the full 768-d embedding (5-fold CV, logistic regression).

Figures are written to tmp/ as fig_pca_<noun>.pdf (override with --outdir).
"""

import argparse
import json
import logging
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from analysis.noun_adjectives import NOUNS

# Which checkpoints to probe: every text point of the main results figure, written by
# analysis/dump_probe_models.py so this script and the figure cannot name different runs.
# Keys are "<family>-<group>-text"; values are the run dirs of that point's seeds.
MANIFEST = "analysis/probe_models.json"
PRETRAINED = "sentence-transformers/all-mpnet-base-v2"
FAMILY_ORDER = ["infonce", "siglip", "mse", "cosent"]
GROUP_ORDER = ["random", "nv-mined", "ours-ungraded", "ours-graded", "ours-mixed"]
BLUE, RED = "#1f77b4", "#d62728"


def load_models(manifest_path, all_seeds):
    """{label: checkpoint dir}: the pretrained encoder plus every text point of the figure.

    A point has one run per seed. Probing all three triples the embedding cost, so by default
    only the base-seed run is taken -- the one whose name carries no `seed-` token.
    """
    with open(manifest_path) as handle:
        manifest = json.load(handle)
    models = {"pretrained": PRETRAINED}
    for family in FAMILY_ORDER:
        for group in GROUP_ORDER:
            runs = manifest[f"{family}-{group}-text"]
            if all_seeds:
                for run in runs:
                    seed = "42" if "__seed-" not in run else run.split("__seed-")[1][:2]
                    models[f"{family}-{group}-s{seed}"] = os.path.join(run, "final")
            else:
                base = [r for r in runs if "__seed-" not in r]
                if len(base) != 1:
                    raise SystemExit(f"{family}-{group}: expected one base-seed run, got {base}")
                models[f"{family}-{group}"] = os.path.join(base[0], "final")
    return models

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)


def top_adjectives(adj_json: str, noun: str, k: int) -> list:
    with open(adj_json) as f:
        data = json.load(f)
    return [a for a, _, _ in data[noun]["top_adjectives"][:k]]


def probe_auc(emb: np.ndarray, labels: np.ndarray, seed: int = 0) -> float:
    """5-fold CV AUC of a linear probe on the full embedding."""
    if labels.sum() < 25 or (~labels.astype(bool)).sum() < 25:
        return float("nan")
    clf = LogisticRegression(max_iter=2000, C=1.0)
    scores = cross_val_score(clf, emb, labels, cv=5, scoring="roc_auc", n_jobs=5)
    return float(scores.mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--products", default="tmp/products_labeled.parquet")
    parser.add_argument("--adj_json", default="tmp/noun_adjectives.json")
    parser.add_argument("--outdir", default="tmp", help="where figures are written")
    parser.add_argument(
        "--n_per_noun", type=int, default=None,
        help="cap products per category; default uses every product in the category",
    )
    parser.add_argument("--top_k_adj", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nouns", nargs="*", default=NOUNS)
    parser.add_argument("--manifest", default=MANIFEST)
    parser.add_argument("--all_seeds", action="store_true",
                        help="probe every seed of each point, not just the base-seed run")
    # Every model is probed; only these get PCA panels, since one scatter column per model
    # is unreadable at twenty models.
    parser.add_argument("--pca_models", nargs="*",
                        default=["pretrained", "mse-ours-ungraded", "mse-ours-graded"])
    args = parser.parse_args()

    models = load_models(args.manifest, args.all_seeds)
    unknown = [m for m in args.pca_models if m not in models]
    if unknown:
        raise SystemExit(f"--pca_models not in the manifest: {unknown}; have {list(models)}")

    rng = np.random.default_rng(args.seed)
    df = pd.read_parquet(args.products)
    logger.info(f"loaded {len(df)} labeled products")

    # sample the product set for each noun up front so both models embed
    # exactly the same documents
    noun_samples = {}
    for noun in args.nouns:
        mask = df["nouns"].apply(lambda ns, n=noun: n in ns)
        sub = df[mask]
        if args.n_per_noun and len(sub) > args.n_per_noun:
            idx = rng.choice(len(sub), args.n_per_noun, replace=False)
            sub = sub.iloc[np.sort(idx)]
        noun_samples[noun] = sub.reset_index(drop=True)
        logger.info(f"{noun}: {int(mask.sum())} products -> {len(sub)} sampled")

    # embed each unique document once per model
    all_texts = pd.unique(
        pd.concat([s["product_text"] for s in noun_samples.values()])
    ).tolist()
    logger.info(f"{len(all_texts)} unique documents to embed per model")

    os.makedirs(args.outdir, exist_ok=True)
    adjectives_by_noun = {noun: top_adjectives(args.adj_json, noun, args.top_k_adj)
                          for noun in args.nouns}
    labels_by = {(noun, adj): noun_samples[noun]["adjs"].apply(
                     lambda a, x=adj: x in a).to_numpy().astype(int)
                 for noun in args.nouns for adj in adjectives_by_noun[noun]}

    # One model at a time: twenty models' embeddings of every product would be about 12 GB
    # held at once, and nothing needs two models in memory together. Only the PCA panels'
    # models keep anything past their turn, and that is two coordinates per product.
    summary, coords_by = [], {}
    for name, path in models.items():
        logger.info(f"embedding with {name} ({path})")
        model = SentenceTransformer(path, device="cuda")
        vecs = model.encode(
            all_texts,
            batch_size=args.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        del model
        torch.cuda.empty_cache()
        lookup = {t: v for t, v in zip(all_texts, vecs)}

        for noun in args.nouns:
            sub = noun_samples[noun]
            emb = np.stack([lookup[t] for t in sub["product_text"]])
            if name in args.pca_models:
                coords_by[name, noun] = PCA(
                    n_components=2, random_state=args.seed).fit_transform(emb)
            for adj in adjectives_by_noun[noun]:
                labels = labels_by[noun, adj]
                summary.append({
                    "noun": noun,
                    "adjective": adj,
                    "model": name,
                    "n": len(sub),
                    "n_positive": int(labels.sum()),
                    "probe_auc": probe_auc(emb, labels),
                })
            del emb
        del lookup, vecs
        logger.info(f"{name}: probed {len(args.nouns)} categories")

    sm = pd.DataFrame(summary)

    for noun in args.nouns:
        sub, adjectives = noun_samples[noun], adjectives_by_noun[noun]
        fig, axes = plt.subplots(
            len(adjectives), len(args.pca_models),
            figsize=(4.0 * len(args.pca_models), 3.4 * len(adjectives)), squeeze=False,
        )
        for col, name in enumerate(args.pca_models):
            coords = coords_by[name, noun]
            for row, adj in enumerate(adjectives):
                labels = labels_by[noun, adj]
                auc = sm[(sm.noun == noun) & (sm.adjective == adj)
                         & (sm.model == name)].probe_auc.iloc[0]
                ax = axes[row][col]
                neg = labels == 0
                ax.scatter(
                    coords[neg, 0], coords[neg, 1], s=2, c=RED, alpha=0.15,
                    linewidths=0, label=f"not {adj}",
                )
                ax.scatter(
                    coords[~neg, 0], coords[~neg, 1], s=2, c=BLUE, alpha=0.45,
                    linewidths=0, label=adj,
                )
                ax.set_title(
                    f"{name} | {noun}: {adj} (n+={int(labels.sum())}, AUC={auc:.2f})",
                    fontsize=9,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0 and col == 0:
                    ax.legend(markerscale=4, fontsize=7, loc="best")

        fig.suptitle(f"PCA of product embeddings: {noun}", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.98])
        out = os.path.join(args.outdir, f"fig_pca_{noun}.pdf")
        fig.savefig(out, dpi=200)
        plt.close(fig)
        logger.info(f"wrote {out}")

    csv = os.path.join("tmp", "pca_probe_auc.csv")
    sm.to_csv(csv, index=False)
    logger.info(f"wrote {csv}")

    csv_wide = os.path.join("tmp", "pca_probe_auc_wide.csv")
    wide = sm.pivot_table(
        index=["noun", "adjective", "n_positive"], columns="model", values="probe_auc"
    ).reset_index()
    wide.to_csv(csv_wide, index=False)
    logger.info(f"wrote {csv_wide}")

    # Mean AUC per (family, group), the same grid the results figure plots, with the pretrained
    # encoder as the row every fine-tuned cell moved away from.
    means = sm.groupby("model").probe_auc.mean()
    n_pairs = len(sm) // sm.model.nunique()
    print(f"\nmean probe AUC over {n_pairs} (noun, adjective) pairs, "
          f"{sm.model.nunique()} models")
    print(f"  pretrained {means['pretrained']:.3f}\n")
    header = "  " + "family  ".ljust(10) + "".join(g.ljust(16) for g in GROUP_ORDER)
    print(header)
    for family in FAMILY_ORDER:
        cells = []
        for group in GROUP_ORDER:
            keys = [m for m in means.index if m.startswith(f"{family}-{group}")]
            value = means[keys].mean()
            cells.append(f"{value:.3f}".ljust(16))
        print("  " + family.ljust(10) + "".join(cells))


if __name__ == "__main__":
    main()
